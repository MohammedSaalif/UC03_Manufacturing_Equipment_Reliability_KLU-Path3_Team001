from pathlib import Path
import pandas as pd
import numpy as np
root=Path(__file__).resolve().parents[1]/'Outputs'
def csv(file):
    return pd.read_csv(root/(file+'.csv'))
def parquet(file,cols=None):
    return pd.read_parquet(root/(file+'.parquet'),columns=cols)
raw=parquet('01_lineage')
audit=csv('01_security_injection_audit')
assert set(audit.delivery)==set(raw.loc[raw.note_tampered.eq(1),'delivery'])
a,b=[parquet(k+'_features',['equipment_id','clean_operator_note','note_tampered']) for k in ('train','test')]
assert set(a.equipment_id).isdisjoint(b.equipment_id)
assert len(a)+len(b)==raw.disposition.eq('retained').sum()==471839
for split in [a,b]:
    assert split.loc[split.note_tampered.eq(1),'clean_operator_note'].eq('[QUARANTINED_ADVERSARIAL_NOTE]').all()
q=csv('04_ranked_inspection_queue')
d=parquet('04_inspector')
assert d[['p_low','p_high','hours_low','hours_high']].notna().all().all()
assert (d.p_low<=d.p_high).all() and (d.hours_low<=d.hours_high).all()
assert len(q)<=len(b)//10 and q.record_id.equals(d[d.inspect].record_id.reset_index(drop=True))
assert np.allclose(q.net_units,100*q.p_stop-5*(1-q.p_stop)-1)
assert q.net_units.is_monotonic_decreasing and q.net_units.min()>0
for r in csv('04_capacity').itertuples():
    hits=d.stop_next_24h.iloc[:r.n].sum()
    assert r.n<=len(d)*r.capacity//100 and r.hits==hits
    assert r.cost==100*(d.stop_next_24h.sum()-hits)+5*(r.n-hits)+r.n
assert csv('03_ablation_comparison').query('selected').cost.item()==csv('04_capacity').query('capacity==10').cost.item()
assert csv('04_error_investigation').error.value_counts().to_dict()=={'FN':15,'FP':15}
print('Passed lineage, split, quarantine, bounds, queue, scenario cost and failure checks.')
