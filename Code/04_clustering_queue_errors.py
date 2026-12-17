from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from settings import out,sensors,stop,hours,pd,np,savings

train=pd.read_parquet(out/'train_features.parquet',columns=sensors)
d=pd.read_parquet(out/'03_scored.parquet')
median=train.median()
scale=StandardScaler()
x=scale.fit_transform(train.fillna(median))
z=scale.transform(d[sensors].fillna(median))
with threadpool_limits(limits=2):
    km=KMeans(n_clusters=4,n_init=5,random_state=42).fit(x)
    threshold=np.quantile(km.transform(x).min(axis=1),.99)
    distances=km.transform(z)
d['distance']=distances.min(axis=1)
d['outlier']=d.distance>threshold
labels=['G'+str(i+1) for i in distances.argmin(axis=1)]
d['regime']=np.where(d.outlier,'No Stable Group',labels)
d.loc[d.high_disagreement|d.outlier,'evidence_trust_tier']='CONFLICTING_OR_UNCERTAIN'
d['net_units']=savings(d.p_stop)
d=d.sort_values(['net_units','outlier','record_id'],ascending=[False,False,True]).reset_index(drop=True)
d['rank']=d.index+1
d['inspect']=(d['rank']<=len(d)//10)&(d.net_units>0)
d['review_first']=d.outlier & d.inspect
d['missed']=~d.inspect & d[stop].eq(1)
d['false_alarm']=d.inspect & d[stop].eq(0)
d['abs_error']=(d.expected_hours-d[hours]).abs()
d['covered']=d[hours].between(d.hours_low,d.hours_high)
for field,file in [('regime','operating_groups_summary'),('plant_id','plant_audit'),('evidence_trust_tier','trust_audit')]:
    a=d.groupby(field).agg(n=(stop,'size'),stops=(stop,'sum'),risk=(stop,'mean'),predicted=('p_stop','mean'),
          hours=(hours,'mean'),mae=('abs_error','mean'),coverage=('covered','mean'),inspections=('inspect','sum'),
          FN=('missed','sum'),FP=('false_alarm','sum'),**{c:(c,'mean') for c in sensors})
    a['recall']=1-a.FN/a.stops
    a.to_csv(out/f'04_{file}.csv')
cols=['rank','record_id','equipment_id','observed_at','plant_id','equipment_family','regime','review_first',
      'p_stop','p_low','p_high','rate_low','rate_high','expected_hours','hours_low','hours_high','net_units','evidence_trust_tier',
      'risk_sd','high_disagreement','has_visual_patch','missing_sensor_count','invalid_sensor','note_tampered','has_sensor_conflict']+sensors
queue=d.loc[d.inspect,cols]
assert len(queue)<=min(47183,len(d)//10) and queue.net_units.is_monotonic_decreasing
queue.to_csv(out/'04_ranked_inspection_queue.csv',index=False)
pd.concat([d[d.missed].nlargest(15,hours).assign(error='FN'),d[d.false_alarm].nlargest(15,'p_stop').assign(error='FP')])[['error']+cols+[stop,hours]].to_csv(out/'04_error_investigation.csv',index=False)
d[cols+['inspect','clean_operator_note','patch_mean',stop,hours]].to_parquet(out/'04_inspector.parquet',index=False)
scenarios=[]
last=0
units=0
for pct in range(4,21):
    n=min(len(d)*pct//100,int((d.net_units>0).sum()))
    hits=int(d[stop].iloc[:n].sum())
    fn=int(d[stop].sum())-hits
    cost=100*fn+5*(n-hits)+n
    value=d.net_units.iloc[:n].sum()
    scenarios.append(dict(capacity=pct,n=n,hits=hits,FN=fn,FP=n-hits,cost=cost,precision=hits/n,recall=hits/d[stop].sum(),
              baseline=int(d[stop].sum())*100,replay_difference=int(d[stop].sum())*100-cost,
              expected_net=value,marginal_net=value-units,marginal_per_slot=(value-units)/(n-last) if n>last else 0))
    last,units=n,value
pd.DataFrame(scenarios[1:]).to_csv(out/'04_capacity.csv',index=False)
pd.DataFrame([dict(risk_replicas=40,risk_span=.9,horizon=24,cap=10,miss=100,alarm=5,inspection=1,test_fraction=.2,seed=42,
    distance_cut=threshold,quantile=.99,band_level=.95,hours_level=.9,bootstrap=400,selection_tolerance=.01,
    blocked_deliveries=len(pd.read_csv(out/'01_security_injection_audit.csv')),batch_repeats=3,threads=4,
    priority_reviews=queue.review_first.sum(),team='001',batch='KLU&Path3',case='UC03',event='Manthan Hackathon 2.0',
    sentinel=999999,window_short=3,window_long=5,patch_size=8,disagreement_quantile=.95)]).to_csv(out/'04_policy.csv',index=False)
import matplotlib.pyplot as plt
fig,axes=plt.subplots(1,2,figsize=(10,3.3),layout='constrained')
bands=pd.read_csv(out/'03_calibration.csv')
for ax in axes:
    ax.spines[['top','right','left']].set_visible(False)
    ax.grid(axis='y',alpha=.18)
axes[0].plot([0,45],[0,45],ls='--',color='#8499a5')
axes[0].plot(bands.mean_prediction*100,bands.observed*100,'o-',color='#007d77')
axes[0].set(xlabel='Mean predicted risk (%)',ylabel='Observed stops (%)',title='Held-out calibration')
s=pd.DataFrame(scenarios[1:])
axes[1].plot(s.capacity,s.recall*100,'o-',color='#12456c')
axes[1].axvline(10,color='#d96835',ls='--')
axes[1].set(xlabel='Capacity (%)',ylabel='Stops captured (%)',title='Historical queue replay')
fig.savefig(out/'04_performance.png',dpi=175)
