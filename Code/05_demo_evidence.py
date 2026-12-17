"""Prepare model explanations, numeric trees and real inspection pixels for the demo."""
import sys,json
from pathlib import Path
from lightgbm import Booster
from settings import out,np,pd
sys.path.insert(0,str(out.parent/'Dashboard'))
from scoring import load_trees,evaluate,SENSORS

d=pd.read_parquet(out/'04_inspector.parquet')
x=d[SENSORS].copy()
x['heat_per_load']=x.temperature_c/(1+x.load_pct.abs())
x['vibration_per_pressure']=x.vibration_mm_s/(1+x.pressure_bar.abs())
records=[]
def flatten(node,rows):
    i=len(rows)
    rows.append(None)
    if 'leaf_value' in node:
        rows[i]=[-1,0.,0,0,False,node['leaf_value']]
    else:
        assert node['decision_type']=='<=' and node['missing_type']!='Zero'
        left=flatten(node['left_child'],rows)
        right=flatten(node['right_child'],rows)
        rows[i]=[node['split_feature'],node['threshold'],left,right,node['default_left'],0.]
    return i
for task in ('risk','hours'):
    model=Booster(model_file=str(out/f'03_{task}.txt'))
    assert model.feature_name()==list(x)
    for tree in model.dump_model()['tree_info']:
        rows=[]
        flatten(tree['tree_structure'],rows)
        records.extend([[task,tree['tree_index']]+row for row in rows])
    if task=='risk':
        v=model.predict(x,pred_contrib=True,num_threads=4)
        assert np.allclose(1/(1+np.exp(-v.sum(axis=1))),d.p_stop)
        frame=pd.DataFrame(v,columns=list(x)+['baseline'])
        frame.insert(0,'record_id',d.record_id)
        frame.to_parquet(out/'05_contributions.parquet',index=False,compression='zstd')
file=out/'05_trees.parquet'
pd.DataFrame(records,columns=['task','tree','feature','threshold','left','right','default','value']).to_parquet(file,index=False)
trees=load_trees(file)
for _,row in d.sample(1000,random_state=42).iterrows():
    assert np.allclose(evaluate(trees,row[SENSORS].values),[row.p_stop,row.expected_hours],atol=1e-10,rtol=0)
# Resolve a real source patch by equipment and timestamp, including collapsed deliveries.
keys=set(zip(d.equipment_id,d.observed_at))
pixels={}
with next((out.parent/'data').glob('*.json')).open() as f:
    for line in f:
        if not line.lstrip().startswith('{'): continue
        item=json.loads(line.strip().rstrip(','))
        k=(item['equipment_id'],item['observed_at'])
        patch=item.get('inspection_patch')
        if k in keys and isinstance(patch,list) and len(patch)==8 and all(isinstance(row,list) and len(row)==8 for row in patch):
            pixels.setdefault(k,(item['record_id'],bytes(np.asarray(item['inspection_patch'],dtype='uint8'))))
rows=[(r.record_id,*pixels[(r.equipment_id,r.observed_at)]) for r in d[d.has_visual_patch.eq(1)].itertuples()]
pd.DataFrame(rows,columns=['record_id','delivery_record','pixels']).to_parquet(out/'05_patches.parquet',index=False)
print(len(rows),'source patches. Both exported models match the saved forecasts on all sampled rows.')
