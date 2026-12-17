"""LightGBM numeric trees, exported for local inference without a native runtime."""
import numpy as np
import pandas as pd
SENSORS=['temperature_c','vibration_mm_s','pressure_bar','load_pct','operating_hours']
LABELS=['Temperature','Vibration','Pressure','Load','Operating hours','Heat / load','Vibration / pressure']
def features(x):
    a,b,c,d,e=x
    return [a,b,c,d,e,a/(1+abs(d)),b/(1+abs(c))]

def evaluate(trees,values):
    x=features(values)
    results=[]
    for task in ['risk','hours']:
        total=0.
        for nodes in trees[task]:
            i=0
            while nodes[i][0]>=0:
                j,cut,left,right,default,_=nodes[i]
                v=x[j]
                i=(left if default else right) if np.isnan(v) else (left if v<=cut else right)
            total+=nodes[i][-1]
        results.append(total)
    return 1/(1+np.exp(-results[0])),np.clip(results[1],0,24)

def load_trees(path):
    frame=pd.read_parquet(path)
    return {task:[list(t[['feature','threshold','left','right','default','value']].itertuples(index=False,name=None))
                  for _,t in group.groupby('tree')] for task,group in frame.groupby('task')}
