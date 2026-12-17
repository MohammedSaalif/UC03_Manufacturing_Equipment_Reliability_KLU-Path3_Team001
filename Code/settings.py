from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

out=Path(__file__).resolve().parents[1]/'Outputs'
sensors=['temperature_c','vibration_mm_s','pressure_bar','load_pct','operating_hours']
stop='stop_next_24h'
hours='downtime_hours_24h'
def partition(frame,seed):
    splitter=GroupShuffleSplit(n_splits=1,test_size=.2,random_state=seed)
    a,b=next(splitter.split(frame,groups=frame.equipment_id))
    assert not set(frame.equipment_id.iloc[a]).intersection(frame.equipment_id.iloc[b])
    return [frame.iloc[i].reset_index(drop=True) for i in (a,b)]

def savings(p):
    return 100*p-5*(1-p)-1

def evaluate(y,p):
    order=np.argsort(-p,kind='stable')[:len(y)//10]
    order=order[savings(p[order])>0]
    hit=int(y[order].sum())
    missed=int(y.sum()-hit)
    false=len(order)-hit
    return dict(inspections=len(order),hits=hit,FN=missed,FP=false,cost=100*missed+5*false+len(order))
