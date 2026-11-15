"""Reproduce original sweeps with additional within-hidden-layer diagnostics."""
from pathlib import Path
import ast, hashlib, json, concurrent.futures
import numpy as np
OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
SOURCE=ROOT/'analysis/generate_main_figures/run.py'

def run(task):
 kind,value,seed=task
 dest=OUT/f'{kind}_{value}_seed_{seed}.json'
 if dest.exists():return str(dest.name)+' cached'
 original=SOURCE.read_text()
 source=original.replace('            # These are the core diagnostics:', '            capture(locals())\n            # These are the core diagnostics:')
 names={n.name for n in ast.parse(original).body if isinstance(n,ast.FunctionDef) and n.lineno<654}
 functions=[n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name in names]
 records=[]
 def capture(state):
  offset=0
  for layer,n in enumerate(state['neuron_counts'][:-1],1):
   active=int(np.sum(state['active_neuron_indices'][sum(state['neuron_counts'][:layer-1]):sum(state['neuron_counts'][:layer])]))
   sl=slice(offset,offset+active);offset+=active
   actual=state['actual_activity_change'][sl]
   row=dict(step=state['step'],layer=layer,active_neurons=active)
   for key,field in [('raw','raw_negative_gradient'),('scaled','diagonal_prediction')]:
    pred=state[field][sl]
    denom=np.linalg.norm(actual-actual.mean())*np.linalg.norm(pred-pred.mean()) if active else 0
    row[key]=float(np.corrcoef(actual,pred)[0,1]) if active>=3 and denom>1e-30 else None
   records.append(row)
 ns={'np':np,'capture':capture}
 exec(compile(ast.Module(body=functions,type_ignores=[]),str(SOURCE),'exec'),ns)
 cfg=dict(width=value if kind=='width' else 32,depth=3 if kind=='width' else value,eta=.005,n_steps=2000,diag_every=40,full_jacobian=False,network_seed=(1000 if kind=='width' else 4000)+seed,data_seed=(2000 if kind=='width' else 5000)+seed,sampling_seed=(3000 if kind=='width' else 6000)+seed)
 history,_,_=ns['run_experiment'](**cfg)
 dest.write_text(json.dumps(dict(config=cfg,source_sha256=hashlib.sha256(original.encode()).hexdigest(),records=records,pooled_history=history),indent=2)+'\n')
 return dest.name
if __name__=='__main__':
 tasks=[('width',w,s) for w in [4,8,12,16,24,32,48,64,96,128,192,256,384,512] for s in range(10)]+[('depth',d,s) for d in range(2,9) for s in range(10)]
 with concurrent.futures.ProcessPoolExecutor(max_workers=4) as pool:
  for i,result in enumerate(pool.map(run,tasks),1):print(f'{i}/{len(tasks)} {result}',flush=True)
