"""Draw the session-level assay reliability and animal-level prediction result."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    args=parser.parse_args()
    results=json.loads((args.root/'cohort-results.json').read_text())
    fig, (left, right)=plt.subplots(1,2,figsize=(8.9,3.7),layout='constrained')
    colors=plt.get_cmap('tab10').colors
    mice=[f['mouse'] for f in results['held_out']]
    for i, mouse in enumerate(mice):
        sessions=[s for name,s in results['sessions'].items() if name.split('_')[1]==mouse]
        left.scatter([s['reliability'] for s in sessions], [s['endpoint_reliability'] for s in sessions],
                     s=39, color=colors[i], alpha=.85,edgecolors='white',linewidth=.4)
    left.axvline(.3,color='.45',ls=':',lw=1)
    left.axhline(.3,color='.45',ls=':',lw=1)
    left.set(xlabel='Repeatability of pretraining influence',
             ylabel='Repeatability of activity change', title='Two measurements in each session')
    left.xaxis.set_major_locator(MaxNLocator(5)); left.yaxis.set_major_locator(MaxNLocator(5))
    gains=100*np.array([f['incremental_r2'] for f in results['held_out']])
    right.axvline(0,color='.45',lw=.9)
    for i,gain in enumerate(gains):
        right.hlines(i,0,gain,color=colors[i],lw=2.3)
        right.scatter(gain,i,s=42,color=colors[i],zorder=3)
    right.set(yticks=range(len(mice)),yticklabels=[m+(' (development)' if i==0 else '') for i,m in enumerate(mice)],
              xlabel='Change in held-out R² (percentage points)',title='Prediction in each held-out mouse')
    right.invert_yaxis()
    right.set_xlim(-.85,.85)
    for ax in [left,right]:
        ax.spines[['top','right']].set_visible(False)
        ax.title.set_fontsize(11)
        ax.tick_params(labelsize=9)
    fig.savefig(args.root/'optical-credit.png',dpi=180)
    plt.close(fig)


if __name__=='__main__':
    main()
