from time import perf_counter
from lightgbm import LGBMClassifier,LGBMRegressor
from sklearn.metrics import roc_auc_score,average_precision_score
from settings import out,sensors,stop,hours,partition,evaluate,pd,np

fit,held=partition(pd.read_parquet(out/'train_features.parquet'),43)
validation,cal=partition(held,44)
test=pd.read_parquet(out/'test_features.parquet')
base=sensors+['heat_per_load','vibration_per_pressure']
history=base+list(fit.filter(regex='_(delta_1|roll3_mean|roll5_std|dev_from_roll3)$'))
vision=history+list(fit.filter(regex='^patch_'))
full=vision+list(fit.filter(regex='^kw_'))
results=[]
predictions={}
for name,cols in zip('ABCD',[base,history,vision,full]):
    assert not set(cols)&{hours,stop}
    opts=dict(n_estimators=80,learning_rate=.075,num_leaves=20,min_child_samples=100,
              n_jobs=4,verbosity=-1,random_state=42,deterministic=True,force_col_wise=True)
    clf=LGBMClassifier(**opts).fit(fit[cols],fit[stop])
    valid=fit[hours].notna()
    reg=LGBMRegressor(**opts).fit(fit.loc[valid,cols],fit.loc[valid,hours])
    v=evaluate(validation[stop].values,clf.predict_proba(validation[cols])[:,1])
    def predict(d):
        return clf.predict_proba(d[cols])[:,1],reg.predict(d[cols]).clip(0,24)
    cp,ch=predict(cal)
    times=[]
    for _ in range(3):
        start=perf_counter()
        p,h=predict(test)
        times.append(1000*(perf_counter()-start))
    predictions[name]=(p,h,cp,ch,cols,clf,reg)
    err=test[hours]-h
    y=test[stop].values
    results.append(dict(model=name,features=len(cols),validation_cost=v['cost'],**evaluate(y,p),
        MAE=err.abs().mean(),RMSE=np.sqrt((err**2).mean()),batch_ms=np.median(times),
        auc=roc_auc_score(y,p),AP=average_precision_score(y,p),brier=np.mean((p-y)**2)))
    print(results[-1],flush=True)
table=pd.DataFrame(results)
# Prefer the simplest model within one percent of the minimum validation cost.
table['selected']=table.index==table.index[table.validation_cost<=1.01*table.validation_cost.min()][0]
table.to_csv(out/'03_ablation_comparison.csv',index=False)
key=table.loc[table.selected,'model'].item()
p,h,cp,ch,cols,clf,reg=predictions[key]
for model,task in [(clf,'risk'),(reg,'hours')]:
    model.booster_.save_model(str(out/f'03_{task}.txt'))
test['p_stop']=p
test['expected_hours']=h
# Cross-modality sensitivity. All alternatives are frozen before comparing test errors.
test['risk_sd']=np.std([x[0] for x in predictions.values()],axis=0)
cut=np.quantile(np.std([x[2] for x in predictions.values()],axis=0),.95)
test['high_disagreement']=test.risk_sd>cut
# Fixed calibration deciles. Bootstrap whole machines to preserve repeated observations.
edges=np.unique(np.quantile(cp,np.arange(.1,1,.1)))
rng=np.random.default_rng(42)
bands=[]
for i in range(len(edges)+1):
    m=np.searchsorted(edges,cp)==i
    t=np.searchsorted(edges,p)==i
    if not m.any(): continue
    g=cal[m].groupby('equipment_id')[stop].agg(['sum','size']).values
    boot=g[rng.integers(len(g),size=(400,len(g)))].sum(axis=1)
    lo,hi=np.quantile(boot[:,0]/boot[:,1],[.025,.975])
    radius=np.nanquantile(abs(cal.loc[m,hours]-ch[m]),.9,method='higher')
    test.loc[t,['band','rate_low','rate_high']]=[i+1,lo,hi]
    test.loc[t,'hours_low']=np.maximum(0,h[t]-radius)
    test.loc[t,'hours_high']=np.minimum(24,h[t]+radius)
    bands.append(dict(band=i+1,cal_n=m.sum(),test_n=t.sum(),mean_prediction=p[t].mean(),
                      observed=test.loc[t,stop].mean(),rate_low=lo,rate_high=hi,radius=radius))
pd.DataFrame(bands).to_csv(out/'03_calibration.csv',index=False)
pd.DataFrame([dict(fit=len(fit),validation=len(validation),calibration=len(cal),sd_cut=cut,
    coverage=test[hours].between(test.hours_low,test.hours_high)[test[hours].notna()].mean(),
    disagreement=test.high_disagreement.sum())]).to_csv(out/'03_diagnostics.csv',index=False)
test.to_parquet(out/'03_scored.parquet',index=False,compression='zstd')

# Reweight complete machines by their multiplicity in each bootstrap draw.
ids,unique=pd.factorize(fit.equipment_id)
replicas=[]
rng=np.random.default_rng(42)
for draw in range(40):
    weights=np.bincount(rng.integers(len(unique),size=len(unique)),minlength=len(unique))
    bootstrap_model=LGBMClassifier(**opts).fit(fit[cols],fit[stop],sample_weight=weights[ids])
    replicas.append(bootstrap_model.predict_proba(test[cols])[:,1])
test['p_low'],test['p_high']=np.quantile(replicas,[.05,.95],axis=0)
test.to_parquet(out/'03_scored.parquet',index=False,compression='zstd')
