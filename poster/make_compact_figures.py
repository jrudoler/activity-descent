"""Render compact poster evidence from saved snapshots and exact sweep coordinates."""
from pathlib import Path
import json, os
os.environ.setdefault('MPLCONFIGDIR','/tmp/adescent-matplotlib')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'figures'
plt.rcParams.update({'font.family':'sans-serif','font.size':16,'axes.labelsize':16,
 'axes.titlesize':16,'xtick.labelsize':16,'ytick.labelsize':16,'pdf.fonttype':42,
 'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white','axes.facecolor':'white'})
colors=['#059669','#2563eb','#d97706']
names=['kernel_prediction','diagonal_prediction','raw_negative_gradient']
for width in [8,48]:
 d=json.loads((OUT/f'example_width_{width}.json').read_text())
 actual=np.asarray(d['actual_activity_change']);z=lambda v:(v-np.mean(v))/np.std(v)
 fig,ax=plt.subplots(figsize=(5.8,5.3));fig.subplots_adjust(left=.18,right=.98,bottom=.19,top=.88)
 bound=max(np.max(np.abs(z(actual))),*[np.max(np.abs(z(np.asarray(d[n])))) for n in names])*1.08
 ax.plot([-bound,bound],[-bound,bound],'--',color='#999999',lw=1)
 ax.axhline(0,color='#eeeeee',lw=.6);ax.axvline(0,color='#eeeeee',lw=.6)
 for name,label,color,marker in zip(names,['Full','Scaled','Unscaled'],colors,['o','s','o']):
  v=np.asarray(d[name]);r=np.corrcoef(actual,v)[0,1]
  ax.scatter(z(v),z(actual),s=28,marker=marker,facecolors='none' if name==names[0] else color,
    edgecolors=color,linewidths=.9,alpha=.45,label=f'{label}: {r:.3f}',zorder=4 if name==names[0] else 3)
 ax.set_xlim(-bound,bound);ax.set_ylim(-bound,bound)
 ax.set_xticks([-2,0,2]);ax.set_yticks([-2,0,2]);ax.set_xlabel('Prediction (z score)');ax.set_ylabel(r'$\Delta A$ (z score)')
 # Bottom-right inset uses the same prediction colors as the shared key.
 correlations=[float(np.corrcoef(actual,np.asarray(d[n]))[0,1]) for n in names]
 inset=ax.inset_axes([.56,.075,.41,.30],zorder=10)
 inset.bar(range(3),correlations,color=colors,width=.62)
 inset.set_ylim(0,1.24);inset.set_yticks([0,1])
 inset.set_xticks(range(3),['Full','Scaled','Unscaled'])
 inset.tick_params(axis='both',labelsize=10,length=2,pad=2)
 inset.set_title('Pearson r',fontsize=11,pad=3)
 for j,r in enumerate(correlations):
  inset.text(j,r+.035,f'{r:.3f}',ha='center',va='bottom',fontsize=9)
 for spine in inset.spines.values():spine.set_linewidth(.6)
 ax.set_title(f'Width {width}: alignment',fontweight='bold')
 fig.savefig(OUT/f'alignment_overlay_{width}.pdf');plt.close(fig)
 phi=np.asarray(d['Phi']);mask=np.ones_like(phi,dtype=bool);start=0
 for count in d['neuron_counts']:mask[start:start+count,start:start+count]=False;start+=count
 cmap=LinearSegmentedColormap.from_list('kernel',['#b2182b','white','#2166ac']);cmap.set_bad('#eeeeee')
 fig,ax=plt.subplots(figsize=(4,3.7));fig.subplots_adjust(left=.12,right=.76,bottom=.17,top=.88)
 lim=np.max(np.abs(phi));im=ax.imshow(np.ma.array(phi,mask=mask),cmap=cmap,vmin=-lim,vmax=lim,interpolation='nearest')
 for b in np.cumsum(d['neuron_counts'])[:-1]:ax.axhline(b-.5,color='#888888',lw=.5);ax.axvline(b-.5,color='#888888',lw=.5)
 ax.set_xticks([]);ax.set_yticks([]);ax.set_xlabel('Neuron');ax.set_ylabel('Neuron');ax.set_title(f'Width {width}: kernel',fontsize=16,fontweight='bold')
 cb=fig.colorbar(im,cax=fig.add_axes([.80,.17,.035,.71]));cb.ax.tick_params(labelsize=13)
 fig.savefig(OUT/f'kernel_compact_{width}.pdf');plt.close(fig)
records=json.loads((OUT/'sweep_plot_coordinates.json').read_text())
for which in ['width','depth']:
 fig,ax=plt.subplots(figsize=(8.5,4.3));fig.subplots_adjust(left=.13,right=.98,bottom=.24,top=.86)
 for name,color,marker in [('raw',colors[2],'o'),('diagonal',colors[1],'s')]:
  d=records[which][name];ax.fill(d['band_x'],d['band_y'],color=color,alpha=.15,lw=0)
  ax.plot(d['x'],d['mean'],color=color,marker=marker,ms=4,lw=1.8,ls='--' if name=='diagonal' else '-')
 ax.set_ylim(.5,1.05);ax.set_yticks([.6,.8,1.0]);ax.set_ylabel('Pearson r')
 if which=='width':
  ax.set_xscale('log',base=2);ticks=[4,8,16,32,64,128,256,512];ax.set_xticks(ticks,labels=[str(t) for t in ticks]);ax.set_xlim(2**1.5,2**9.5)
  ax.set_title('Width (depth = 3)',fontweight='bold');ax.set_xlabel('Hidden layer width')
 else:
  ax.set_xticks(range(2,9));ax.set_xlim(1.7,8.3);ax.set_title('Depth (width = 32)',fontweight='bold');ax.set_xlabel('Number of hidden layers')
 fig.savefig(OUT/f'{which}_compact.pdf');plt.close(fig)
