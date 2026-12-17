from settings import out, sensors, stop, hours, partition, pd, np

train,test=partition(pd.read_parquet(out/'reconciled_eligible_observations.parquet'),42)
profiles=[]
for label,d in [('train',train),('test',test)]:
    d['equipment_family']=d.equipment_family.str.strip().str.lower()
    d['plant_id']=d.plant_id.str.strip().replace('','unknown')
    invalid=d[sensors].ge(100000)
    invalid['vibration_mm_s'] |= d.vibration_mm_s.lt(0)
    invalid['load_pct'] |= ~d.load_pct.between(0,100)&d.load_pct.notna()
    d['invalid_sensor']=invalid.any(axis=1)
    d[sensors]=d[sensors].mask(invalid)
    d['missing_sensor_count']=d[sensors].isna().sum(axis=1)
    d.loc[d.invalid_sensor,'evidence_trust_tier']='CONFLICTING_OR_UNCERTAIN'
    profiles.append(dict(split=label,invalid=int(d.invalid_sensor.sum()),rows=len(d),assets=d.equipment_id.nunique(),stops=d[stop].sum(),
        rate=d[stop].mean(),mean_hours=d[hours].mean(),missing_hours=d[hours].isna().sum(),
        missing_patches=d.has_visual_patch.eq(0).sum(),missing_notes=d.clean_operator_note.eq('').sum(),
        **{c+'_missing':d[c].isna().sum() for c in sensors},**d.evidence_trust_tier.value_counts().to_dict()))
    d.sort_values(['equipment_id','observed_ts'],inplace=True,ignore_index=True)
    g=d.groupby('equipment_id')[sensors]
    prior=g.shift()
    for c in sensors:
        lag=prior[c].groupby(d.equipment_id)
        mean=lag.rolling(3,min_periods=1).mean().droplevel(0)
        d[c+'_delta_1']=d[c]-prior[c]
        d[c+'_roll3_mean']=mean
        d[c+'_roll5_std']=lag.rolling(5,min_periods=2).std().droplevel(0)
        d[c+'_dev_from_roll3']=d[c]-mean
    assert d.loc[~d.equipment_id.duplicated(),'load_pct_roll3_mean'].isna().all()
    d['heat_per_load']=d.temperature_c/(1+d.load_pct.abs())
    d['vibration_per_pressure']=d.vibration_mm_s/(1+d.pressure_bar.abs())
    for flag in ['overheat_temp','vibration_shake','pressure_leak','noise_wear','load_change']:
        d['kw_'+flag]=d.clean_operator_note.str.contains(flag.replace('_','|'),case=False).astype('int8')
    d.to_parquet(out/f'{label}_features.parquet',index=False,compression='zstd')
pd.DataFrame(profiles).to_csv(out/'02_post_split_eda_comparison.csv',index=False)
train.groupby('equipment_family',dropna=False).agg(n=(stop,'size'),risk=(stop,'mean'),downtime=(hours,'mean')).to_csv(out/'02_train_equipment_family_profile.csv')
train.filter(regex='^kw_').sum().to_csv(out/'02_flag_counts.csv')
