"""Plot observed human generalization and the matched-budget network controls."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Rectangle
import numpy as np


def main():
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    root=p.parse_args().root
    result=json.loads((root/'human.json').read_text())
    means=np.array(result['means'])
    with (root/'history-summary.csv').open() as f:
        data={(r['assay'],r['trials'],r['drift'],r['rule']):int(r['reject'])/2 for r in csv.DictReader(f)}
    fig,(left,right)=plt.subplots(1,2,figsize=(10.3,4.0),gridspec_kw={'width_ratios':[1,1.16]},layout='constrained')
    image=left.imshow(means,cmap='RdBu_r',norm=TwoSlopeNorm(0,vmin=-.3,vmax=1.1))
    for i,j in ((4,6),(6,4)):
        left.add_patch(Rectangle((j-.48,i-.48),.96,.96,fill=False,lw=2.0,edgecolor='#242424'))
    left.set(xticks=range(8),xticklabels=range(1,9),yticks=range(8),yticklabels=range(1,9),
             xlabel='Direction tested',ylabel='Direction trained',title='Transfer measured in people')
    fig.colorbar(image,ax=left,shrink=.79,label='Adaptation index')
    schemes=[('sequential','648'),('bracketed','432'),('history','648')]
    labels=['Last event','Bracketed','Full history']
    for shift,color,label,rule in ((-.18,'#007c83','35% misassigned credit','credit_mix'),
                                   (.18,'#b8662d','Correct variable-rate gradient','gain_gd')):
        heights=[data[a,n,'0.25',rule] for a,n in schemes]
        right.bar(np.arange(3)+shift,heights,.33,color=color,label=label)
        for x,h in enumerate(heights):
            right.text(x+shift,h+1.6,f'{h:g}%',ha='center',fontsize=9)
    right.set(xticks=range(3),xticklabels=labels,ylim=(0,103),ylabel='Networks rejected (%)',
              title='Simulation at matched recording cost')
    right.legend(frameon=False,fontsize=9,loc='upper left')
    right.spines[['right','top']].set_visible(False)
    fig.savefig(root/'transfer-evidence.png',dpi=180)
    plt.close(fig)


if __name__=='__main__':
    main()
