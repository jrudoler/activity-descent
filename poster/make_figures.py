"""Poster-specific plots from original seeded examples and saved sweep vectors."""
import ast
import hashlib
import json
import os
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR', '/tmp/adescent-matplotlib')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
OUT = ROOT / 'figures'
SOURCE = REPO / 'analysis/generate_main_figures/run.py'
source = SOURCE.read_text()
functions = [n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.lineno < 654]
ns = {'np': np}
exec(compile(ast.Module(body=functions, type_ignores=[]), str(SOURCE), 'exec'), ns)
plt.rcParams.update({'font.family':'sans-serif', 'font.size':16, 'axes.titlesize':16,
    'axes.labelsize':16, 'xtick.labelsize':14, 'ytick.labelsize':14,
    'figure.facecolor':'white', 'axes.facecolor':'white', 'savefig.facecolor':'white',
    'pdf.fonttype':42, 'axes.spines.top':False, 'axes.spines.right':False})
COLORS = ['#059669','#2563eb','#d97706']
NAMES = ['kernel_prediction','diagonal_prediction','raw_negative_gradient']
TITLES = ['Full kernel','Diagonal','Raw gradient']
for width in [8,48]:
    cache = OUT / f'example_width_{width}.json'
    if not cache.exists():
        if width == 8:
            cache.write_bytes((REPO/'paper/cosyne_2027/figures/example_width_8.json').read_bytes())
        else:
            config = dict(width=width,depth=3,eta=0.005,n_steps=3000,diag_every=30,
                network_seed=100,data_seed=200,sampling_seed=300)
            _, snap, _ = ns['run_experiment'](**config)
            result = {k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in snap.items()}
            result.update(config=config,source_sha256=hashlib.sha256(source.encode()).hexdigest())
            cache.write_text(json.dumps(result,indent=2)+'\n')
    d = json.loads(cache.read_text())
    phi = np.asarray(d['Phi'])
    # Gray off-block areas mean "not shown", rather than zero cross-layer coupling.
    mask = np.ones_like(phi,dtype=bool)
    start=0
    for count in d['neuron_counts']:
        mask[start:start+count,start:start+count]=False
        start+=count
    cmap=LinearSegmentedColormap.from_list('kernel',['#b2182b','white','#2166ac'])
    cmap.set_bad('#eeeeee')
    fig, ax=plt.subplots(figsize=(5.8,3.25))
    fig.subplots_adjust(left=.10,right=.78,bottom=.15,top=.89)
    lim=np.max(np.abs(phi))
    im=ax.imshow(np.ma.array(phi,mask=mask),cmap=cmap,vmin=-lim,vmax=lim,interpolation='nearest')
    for b in np.cumsum(d['neuron_counts'])[:-1]:
        ax.axhline(b-.5,color='#888888',lw=.6);ax.axvline(b-.5,color='#888888',lw=.6)
    ax.set_xticks([]);ax.set_yticks([])
    ax.set_xlabel('Neuron');ax.set_ylabel('Neuron')
    ax.set_title(f'Width {width}',fontweight='bold',pad=8)
    cax=fig.add_axes([.77,.15,.025,.74]);fig.colorbar(im,cax=cax)
    fig.savefig(OUT/f'kernel_width_{width}.pdf');plt.close(fig)
    fig, axes=plt.subplots(1,3,figsize=(11.4,3.25),sharex=True,sharey=True)
    fig.subplots_adjust(left=.10,right=.98,bottom=.24,top=.77,wspace=.17)
    actual=np.asarray(d['actual_activity_change'])
    z=lambda v:(v-np.mean(v))/np.std(v)
    az=z(actual)
    bound=max(np.max(np.abs(az)),*[np.max(np.abs(z(np.asarray(d[n])))) for n in NAMES])*1.08
    for ax,name,title,color in zip(axes,NAMES,TITLES,COLORS):
        predicted=np.asarray(d[name]);r=np.corrcoef(actual,predicted)[0,1]
        ax.axhline(0,color='#dddddd',lw=.6);ax.axvline(0,color='#dddddd',lw=.6)
        ax.plot([-bound,bound],[-bound,bound],ls='--',lw=1,color='#999999')
        ax.scatter(z(predicted),az,s=24,color=color,alpha=.8,edgecolors='none')
        ax.set_xlim(-bound,bound);ax.set_ylim(-bound,bound)
        ax.set_title(f'{title}\n$r={r:.3f}$',color=color)
        ax.set_xticks([-2,0,2]);ax.set_yticks([-2,0,2])
    axes[0].set_ylabel(r'Observed $\Delta A$ (z score)')
    fig.supxlabel('Prediction (z score)',y=.02,fontsize=16)
    fig.savefig(OUT/f'alignment_width_{width}.pdf');plt.close(fig)
    print('Example',width, {n:round(float(np.corrcoef(actual,np.asarray(d[n]))[0,1]),6) for n in NAMES},flush=True)

# Recover exact saved polyline coordinates, not pixel estimates or new simulations.
import pdfplumber
sweep_source=REPO/'paper/cosyne_2027/figures/original_width_depth_sweeps.pdf'
with pdfplumber.open(sweep_source) as pdf:
    page=pdf.pages[0];curves=page.curves;H=page.height
source_colors={'raw':(0.8509803922,0.4666666667,0.0235294118),
               'diagonal':(0.1450980392,0.3882352941,0.9215686275)}
def same(a,b):
    return isinstance(a,(tuple,list)) and len(a)==3 and max(abs(x-y) for x,y in zip(a,b))<1e-7
records={}
for which,left,n,title,xlabel in [('width',37.075,14,'Vary width (depth = 3)','Hidden layer width'),
        ('depth',256.216818,7,'Vary depth (width = 32)','Number of hidden layers')]:
    fig,ax=plt.subplots(figsize=(8.5,3.2))
    fig.subplots_adjust(left=.12,right=.98,bottom=.24,top=.83)
    records[which]={}
    for name,color in [('raw',COLORS[2]),('diagonal',COLORS[1])]:
        cs=[c for c in curves if same(c['stroking_color'],source_colors[name]) and left<=c['pts'][0][0]<=left+182.618182]
        means=[c for c in cs if len(c['pts'])==n];bands=[c for c in cs if len(c['pts'])==2*n+2]
        assert len(means)==len(bands)==1
        def convert(pts):
            x=(np.asarray(pts)[:,0]-left)/182.618182
            x=2**(x*8+1.5) if which=='width' else x*6.6+1.7
            y=(H-np.asarray(pts)[:,1]-32.715625)/155.232*.55+.5
            return x,y
        bx,by=convert(bands[0]['pts']);x,y=convert(means[0]['pts'])
        ax.fill(bx,by,color=color,alpha=.15,lw=0)
        ax.plot(x,y,color=color,marker='s' if name=='diagonal' else 'o',ls='--' if name=='diagonal' else '-',lw=2,ms=5,label=name.capitalize())
        records[which][name]={'x':x.tolist(),'mean':y.tolist(),'band_x':bx.tolist(),'band_y':by.tolist()}
    ax.set_ylim(.5,1.05);ax.set_yticks([.6,.8,1.0]);ax.set_ylabel('Pearson r')
    if which=='width':
        ax.set_xscale('log',base=2);ticks=[4,8,16,32,64,128,256,512];ax.set_xticks(ticks,labels=[str(x) for x in ticks]);ax.set_xlim(2**1.5,2**9.5)
    else:ax.set_xticks(range(2,9));ax.set_xlim(1.7,8.3)
    ax.set_title(title,fontweight='bold');ax.set_xlabel(xlabel)
    fig.savefig(OUT/f'{which}_sweep.pdf');plt.close(fig)
(OUT/'sweep_plot_coordinates.json').write_text(json.dumps(records,indent=2)+'\n')
