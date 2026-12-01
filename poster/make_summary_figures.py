"""Compact architecture sweeps and unsmoothed seeded training histories."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent/'figures'
plt.rcParams.update({'font.family':'sans-serif','font.size':13,'axes.labelsize':14,
'axes.titlesize':15,'xtick.labelsize':12,'ytick.labelsize':12,'pdf.fonttype':42,
'axes.spines.top':False,'axes.spines.right':False})
records=json.loads((ROOT/'sweep_plot_coordinates.json').read_text())
fig,axes=plt.subplots(1,2,figsize=(8.5,3.1),sharey=True)
fig.subplots_adjust(left=.09,right=.98,bottom=.25,top=.86,wspace=.22)
for ax,which in zip(axes,['width','depth']):
 for name,color,marker in [('raw','#d97706','o'),('diagonal','#2563eb','s')]:
  d=records[which][name];ax.fill(d['band_x'],d['band_y'],color=color,alpha=.15,lw=0)
  ax.plot(d['x'],d['mean'],color=color,marker=marker,ms=3.5,lw=1.6,ls='--' if name=='diagonal' else '-')
 ax.set_ylim(.5,1.05);ax.set_yticks([.6,.8,1.0])
 if which=='width':
  ax.set_xscale('log',base=2);ax.set_xticks([4,16,64,256],labels=['4','16','64','256']);ax.set_xlim(2**1.5,2**9.5)
  ax.set_title('Width (depth = 3)',fontweight='bold');ax.set_xlabel('Hidden layer width')
 else:
  ax.set_xticks(range(2,9));ax.set_xlim(1.7,8.3);ax.set_title('Depth (width = 32)',fontweight='bold');ax.set_xlabel('Hidden layers')
axes[0].set_ylabel('Pearson r')
fig.savefig(ROOT/'architecture_compact.pdf');plt.close(fig)
fig,axes=plt.subplots(2,1,figsize=(8.5,4.0),sharex=True,sharey=True)
fig.subplots_adjust(left=.10,right=.98,bottom=.17,top=.96,hspace=.23)
for ax,width in zip(axes,[8,48]):
 d=json.loads((ROOT/f'training_width_{width}.json').read_text())['history']
 for name,color,style in [('corr_raw_gradient','#d97706','-'),('corr_diagonal','#2563eb','--')]:
  ax.plot(d['step'],d[name],color=color,ls=style,lw=1.15)
 ax.set_ylim(-.05,1.05);ax.set_yticks([0,.5,1]);ax.set_xlim(0,3000)
 ax.text(.02,.08,f'Width {width}',transform=ax.transAxes,fontsize=12,color='#011F5B',bbox=dict(facecolor='white',edgecolor='none',alpha=.85,pad=2))
 ax.set_ylabel('Pearson r')
axes[-1].set_xlabel('SGD step');axes[-1].set_xticks([0,1000,2000,3000])
fig.savefig(ROOT/'training_compact.pdf');plt.close(fig)
