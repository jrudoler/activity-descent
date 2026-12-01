"""Standalone diagnostic; does not edit poster or original analysis."""
from pathlib import Path
import ast, hashlib, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
path=ROOT/'analysis/generate_main_figures/run.py'
original=path.read_text()
# Capture existing diagnostic snapshots without changing RNG or training updates.
source=original.replace('        else:\n            # Cheap path:', '            capture(latest_snapshot)\n        else:\n            # Cheap path:')
functions=[n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name in {m.name for m in ast.parse(original).body if isinstance(m,ast.FunctionDef) and m.lineno<654}]
records=[]
def capture(snapshot):
 offset=0
 for layer,n in enumerate(snapshot['neuron_counts'],1):
  sl=slice(offset,offset+n);offset+=n
  if layer>3: continue # Two-output Pearson correlations are degenerate (+/-1).
  phi=snapshot['Phi'][sl,sl]
  actual=snapshot['actual_activity_change'][sl]
  prediction=snapshot['diagonal_prediction'][sl]
  raw=snapshot['raw_negative_gradient'][sl]
  raw_r=float(np.corrcoef(actual,raw)[0,1]) if n>=3 and np.std(actual)>0 and np.std(raw)>0 else None
  energy=np.sum(phi**2)
  r=float(np.corrcoef(actual,prediction)[0,1]) if n>=3 and np.std(actual)>0 and np.std(prediction)>0 else None
  records.append(dict(width=width,layer=layer,step=int(snapshot['step']),active_neurons=n,diagonality=float(np.sum(np.diag(phi)**2)/energy) if energy>0 else None,alignment=r,raw_alignment=raw_r))
ns={'np':np,'capture':capture}
exec(compile(ast.Module(body=functions,type_ignores=[]),str(path),'exec'),ns)
for width in [8,48]:
 config=dict(width=width,depth=3,eta=.005,n_steps=3000,diag_every=30,network_seed=100,data_seed=200,sampling_seed=300)
 history,snapshot,_=ns['run_experiment'](**config)
 saved=json.loads((ROOT/'poster/figures'/f'example_width_{width}.json').read_text())
 for key in ['actual_activity_change','diagonal_prediction','raw_negative_gradient','Phi']:
  np.testing.assert_allclose(snapshot[key],saved[key],rtol=1e-9,atol=1e-11)
 print(f'Width {width}: final snapshot verified.')
(OUT/'diagnostics.json').write_text(json.dumps(dict(records=records,source_sha256=hashlib.sha256(original.encode()).hexdigest(),config={**config,'width':[8,48]}),indent=2)+'\n')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(figsize=(7.2,4.8))
colors={8:'#d97706',48:'#2563eb'};markers={1:'o',2:'s',3:'^'}
valid=[r for r in records if r['alignment'] is not None and r['diagonality'] is not None]
for w in [8,48]:
 for layer in [1,2,3]:
  rows=[r for r in valid if r['width']==w and r['layer']==layer]
  ax.scatter([r['diagonality'] for r in rows],[r['alignment'] for r in rows],s=25,alpha=.4,color=colors[w],marker=markers[layer],edgecolors='none')
ax.set(xlim=(.60,1.015),ylim=(-.07,1.035),xlabel=r'Diagonal fraction: $\sum_i\Phi_{ii}^2\,/\,\sum_{i,k}\Phi_{ik}^2$',ylabel='Alignment with scaled negative gradient (r)')
ax.set_title('Kernel diagonality versus activity alignment',loc='left',fontsize=13,fontweight='bold',pad=14)
handles=[Line2D([],[],color=colors[w],marker='o',ls='',label=f'Width {w}') for w in [8,48]]+[Line2D([],[],color='#64748b',marker=markers[l],ls='',label=f'Layer {l}') for l in [1,2,3]]
ax.legend(handles=handles,loc='lower right',frameon=False,ncol=2,fontsize=9)
ax.axhline(0,color='#d1d5db',lw=.7,zorder=0)
fig.text(.13,.015,'One point per hidden layer and checkpoint; active neurons only (at least 3).',fontsize=9,color='#475569')
fig.subplots_adjust(left=.13,right=.97,bottom=.18,top=.87)
fig.savefig(OUT/'diagonality-alignment.png',dpi=200)
fig.savefig(OUT/'diagonality-alignment.pdf')
for w in [8,48]:
 for l in [1,2,3]:
  rows=[r for r in valid if r['width']==w and r['layer']==l]
  print(w,l,'n=',len(rows),'D range=',(min(r['diagonality'] for r in rows),max(r['diagonality'] for r in rows)),'r range=',(min(r['alignment'] for r in rows),max(r['alignment'] for r in rows)))
