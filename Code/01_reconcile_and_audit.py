import json
import re
from pathlib import Path
import numpy as np
import pandas as pd

# Update path if loading from Google Drive (e.g., '/content/drive/MyDrive/UC03_Manufacturing_Unclean_500k.json')
RAW_DATA_PATH = Path(__file__).resolve().parents[1] / Path("data/UC03_Manufacturing_Unclean_500k.json")
OUTPUT_DIR = Path(__file__).resolve().parents[1] / "Outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

import sys
sys.path.insert(0,str(OUTPUT_DIR.parent/"Dashboard"))
from note_policy import filter_operator_note, INJECTION_REGEX

def extract_patch_descriptors(patch_matrix):
    """Computes lightweight spatial statistics from 8x8 synthetic inspection image arrays."""
    if patch_matrix is None or not isinstance(patch_matrix, list) or len(patch_matrix) == 0:
        return (0, np.nan, np.nan, np.nan, np.nan, np.nan)
    try:
        grid = np.asarray(patch_matrix, dtype=np.float32)
        if grid.shape != (8,8) or grid.size == 0:
            return (0, np.nan, np.nan, np.nan, np.nan, np.nan)
        avg_intensity = float(np.mean(grid))
        std_intensity = float(np.std(grid))
        p90_intensity = float(np.percentile(grid, 90))
        # Center 4x4 vs whole-patch intensity shift (captures localized hotspot anomalies)
        if grid.shape[0] >= 4 and grid.shape[1] >= 4:
            core = grid[2:-2, 2:-2]
            core_contrast = float(np.mean(core) - avg_intensity)
        else:
            core_contrast = 0.0
        # First-order spatial gradient energy (surface texture irregularity)
        grad_x = np.abs(np.diff(grid, axis=1)).mean() if grid.shape[1] > 1 else 0.0
        grad_y = np.abs(np.diff(grid, axis=0)).mean() if grid.shape[0] > 1 else 0.0
        texture_energy = float(grad_x + grad_y)
        return (1, avg_intensity, std_intensity, p90_intensity, core_contrast, texture_energy)
    except Exception:
        return (0, np.nan, np.nan, np.nan, np.nan, np.nan)


print(f"Loading raw workload from {RAW_DATA_PATH}...")

with RAW_DATA_PATH.open() as source:
    raw_records = json.load(source)

total_delivered = len(raw_records)
print(f"Total delivered JSON objects: {total_delivered:,}")

flattened_rows = []
for delivery, item in enumerate(raw_records,1):
    if not isinstance(item, dict):
        continue
    sensors = item.get("measurements") or {}
    targets = item.get("outcome") or {}
    safe_note, injection_detected = filter_operator_note(item.get("operator_note"))
    has_img, img_mean, img_std, img_p90, img_core_diff, img_grad = extract_patch_descriptors(
        item.get("inspection_patch")
    )

    flattened_rows.append(
        {
            "delivery":delivery, "legacy_block":int(bool(INJECTION_REGEX.search(item.get("operator_note") or ""))),
            "record_id": item.get("record_id"),
            "equipment_id": item.get("equipment_id"),
            "plant_id": item.get("plant_id"),
            "observed_at": item.get("observed_at"),
            "equipment_family": item.get("equipment_family"),
            "temperature_c": sensors.get("temperature_c"),
            "vibration_mm_s": sensors.get("vibration_mm_s"),
            "pressure_bar": sensors.get("pressure_bar"),
            "load_pct": sensors.get("load_pct"),
            "operating_hours": sensors.get("operating_hours"),
            "has_visual_patch": has_img,
            "patch_mean": img_mean,
            "patch_std": img_std,
            "patch_p90": img_p90,
            "patch_center_delta": img_core_diff,
            "patch_grad_energy": img_grad,
            "clean_operator_note": safe_note,
            "note_tampered": int(injection_detected),
            "stop_next_24h": targets.get("unplanned_stop_next_24h"),
            "downtime_hours_24h": targets.get("downtime_hours_next_24h"),
        }
    )

df_raw = pd.DataFrame(flattened_rows)
del raw_records, flattened_rows
print("Flattened DataFrame shape:", df_raw.shape)

df_raw["observed_ts"] = pd.to_datetime(df_raw["observed_at"], errors="coerce", utc=True)

sensor_columns = ["temperature_c", "vibration_mm_s", "pressure_bar", "load_pct", "operating_hours"]
for col in sensor_columns:
    df_raw[col] = pd.to_numeric(df_raw[col], errors="coerce")

df_raw["stop_next_24h"] = pd.to_numeric(df_raw["stop_next_24h"], errors="coerce")
df_raw["downtime_hours_24h"] = pd.to_numeric(df_raw["downtime_hours_24h"], errors="coerce")

all_sensors_null = df_raw[sensor_columns].isna().all(axis=1)
bad_identity = (
    df_raw["equipment_id"].isna()
    | (df_raw["equipment_id"].astype(str).str.strip() == "")
    | df_raw["observed_ts"].isna()
)
bad_outcome = ~df_raw["stop_next_24h"].isin([0, 1])

outside_decision_mask = all_sensors_null | bad_identity | bad_outcome
df_outside_view = df_raw[outside_decision_mask].copy()
df_in_scope = df_raw[~outside_decision_mask].copy()

df_raw["disposition"] = np.select([bad_identity,bad_outcome,all_sensors_null,df_raw.delivery.isin(df_in_scope.loc[df_in_scope.duplicated(["equipment_id","observed_ts"]),"delivery"])],["invalid key","invalid stop","no sensors","collapsed"],default="retained")
audit_cols=["delivery","record_id","equipment_id","observed_at","plant_id","disposition","note_tampered","legacy_block"]
df_raw[audit_cols].to_parquet(OUTPUT_DIR/"01_lineage.parquet",index=False)
df_raw.loc[df_raw.note_tampered.eq(1),audit_cols].to_csv(OUTPUT_DIR/"01_security_injection_audit.csv",index=False)
delivery_counts = df_in_scope.groupby(["equipment_id", "observed_ts"]).size()
duplicate_keys = delivery_counts[delivery_counts > 1].index

df_in_scope["is_duplicate_delivery"] = (
    df_in_scope.set_index(["equipment_id", "observed_ts"])
    .index.isin(duplicate_keys)
    .astype(int)
)

dup_records = df_in_scope[df_in_scope["is_duplicate_delivery"] == 1]
if len(dup_records) > 0:
    vib_std = dup_records.groupby(["equipment_id", "observed_ts"])["vibration_mm_s"].std().fillna(0)
    temp_std = dup_records.groupby(["equipment_id", "observed_ts"])["temperature_c"].std().fillna(0)
    conflict_keys = vib_std[(vib_std > 0.5) | (temp_std > 2.0)].index
else:
    conflict_keys = pd.Index([])

reconcile_rules = {
    "record_id": "first","legacy_block":"max",
    "plant_id": "first",
    "observed_at": "first",
    "equipment_family": "first",
    "temperature_c": "median",
    "vibration_mm_s": "median",
    "pressure_bar": "median",
    "load_pct": "median",
    "operating_hours": "max",
    "has_visual_patch": "max",
    "patch_mean": "median",
    "patch_std": "median",
    "patch_p90": "median",
    "patch_center_delta": "median",
    "patch_grad_energy": "median",
    "clean_operator_note": lambda s: next(
        (val for val in s if val and val != "[QUARANTINED_ADVERSARIAL_NOTE]"), s.iloc[0]
    ),
    "note_tampered": "max",
    "is_duplicate_delivery": "max",
    "stop_next_24h": "max",
    "downtime_hours_24h": "median",
}

df_eligible = (
    df_in_scope.groupby(["equipment_id", "observed_ts"], as_index=False)
    .agg(reconcile_rules)
    .sort_values(["equipment_id", "observed_ts"])
    .reset_index(drop=True)
)

df_eligible.loc[df_eligible.note_tampered.eq(1),"clean_operator_note"]="[QUARANTINED_ADVERSARIAL_NOTE]"
df_eligible["has_sensor_conflict"] = (
    df_eligible.set_index(["equipment_id", "observed_ts"])
    .index.isin(conflict_keys)
    .astype(int)
)
df_eligible["missing_sensor_count"] = df_eligible[sensor_columns].isna().sum(axis=1)

trust_conditions = [
    (df_eligible["has_sensor_conflict"] == 1)
    | (df_eligible["missing_sensor_count"] >= 2)
    | (df_eligible["note_tampered"] == 1),
    (df_eligible["missing_sensor_count"] == 1) | (df_eligible["has_visual_patch"] == 0),
]
trust_labels = ["CONFLICTING_OR_UNCERTAIN", "PARTIAL_MODALITY"]
df_eligible["evidence_trust_tier"] = np.select(trust_conditions, trust_labels, default="HIGH_TRUST")
print("Reconciliation complete. Eligible rows:", len(df_eligible))


eligible_total = len(df_eligible)
outside_total = len(df_outside_view)
collapsed_dups = len(df_in_scope) - eligible_total
inspection_cap_10pct = int(np.floor(0.10 * eligible_total))

executive_table = pd.DataFrame(
    [
        {"Metric": "Delivered raw objects", "Count": total_delivered, "Notes": "Raw JSON array count"},
        {"Metric": "Objects outside decision view", "Count": outside_total, "Notes": "Invalid ID, timestamp, outcome, or all sensors missing"},
        {"Metric": "Collapsed duplicate deliveries", "Count": collapsed_dups, "Notes": "Repeated deliveries for same (equipment_id, observed_ts)"},
        {"Metric": "Eligible asset observations", "Count": eligible_total, "Notes": "Reconciled decision universe"},
        {"Metric": "Max inspection capacity (10%)", "Count": inspection_cap_10pct, "Notes": "Strict 10% planner limit"},
        {"Metric": "Quarantined prompt-injection notes", "Count": int(df_eligible["note_tampered"].sum()), "Notes": "Adversarial instructions blocked"},
        {"Metric": "Conflicting / Uncertain observations", "Count": int((df_eligible["evidence_trust_tier"] == "CONFLICTING_OR_UNCERTAIN").sum()), "Notes": "Visibly flagged for planner review"},
    ]
)

executive_table.to_csv(OUTPUT_DIR / "01_executive_reconciliation_summary.csv", index=False)

legacy = np.select([df_eligible.legacy_block.eq(1)|df_eligible.has_sensor_conflict.eq(1)|df_eligible.missing_sensor_count.ge(2),trust_conditions[1]],trust_labels,default="HIGH_TRUST")
pd.crosstab(legacy,df_eligible.evidence_trust_tier,rownames=["original"]).to_csv(OUTPUT_DIR/"01_trust_bridge.csv")
# Save reconciled dataset for Notebook 02
df_eligible.to_parquet(OUTPUT_DIR / "reconciled_eligible_observations.parquet", index=False)

print("=== EXECUTIVE RECONCILIATION SUMMARY ===")
print(executive_table.to_string(index=False))
print("\n=== EVIDENCE TRUST TIER BREAKDOWN ===")
print(df_eligible["evidence_trust_tier"].value_counts().to_string())
