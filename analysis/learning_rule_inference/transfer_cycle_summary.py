"""Calibrate separately from the evaluation of the three-cue intervention."""
import argparse
import csv
from pathlib import Path
import numpy as np


def summarize(root):
    rules=('gd','gain_gd','gain_psd','credit_mix','credit_next')
    key_fields=('assay','trials','noise','rule')
    data={}
    for filename in sorted(root.glob('run-*.csv')):
        with filename.open() as f:
            for row in csv.DictReader(f):
                key=tuple(row[k] for k in key_fields)
                seed=int(row['seed'])
                values=data.setdefault(key,{})
                if seed in values:
                    raise ValueError(f'duplicate {key} {seed}')
                values[seed]=[float(row['cycle_score']),float(row['swap_score'])]
    for subgroup in sorted({k[:-1] for k in data}):
        def values(rule,first):
            rows=data[subgroup+(rule,)]
            return np.array([rows[s] for s in range(first,first+200)])
        cycle_cut=max(np.nanquantile(values(rule,911000)[:,0],.95,method='higher') for rule in rules[:3])
        swap_cut=np.nanquantile(values('gd',911000)[:,1],.95,method='higher')
        for rule in rules:
            scores=values(rule,921000)
            valid=np.isfinite(scores).all(1)
            yield dict(zip(key_fields,(*subgroup,rule)),valid=int(valid.sum()),total=len(valid),
                       cycle_reject=int(np.sum(scores[:,0]>cycle_cut)),swap_reject=int(np.sum(scores[:,1]>swap_cut)),
                       cycle_cut=cycle_cut,swap_cut=swap_cut)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    args=p.parse_args()
    rows=list(summarize(args.root))
    assert len(rows)==60
    with (args.root/'simulation-summary.csv').open('w') as f:
        out=csv.DictWriter(f,fieldnames=rows[0])
        out.writeheader()
        out.writerows(rows)
    for assay in sorted({r['assay'] for r in rows}):
        print(assay,'[gd, variable gain, preconditioned, 35% miscredit, 100% miscredit]')
        for length in ('216','648'):
            for noise in ('0.1','0.5','1.0'):
                block=[r for r in rows if (r['assay'],r['trials'],r['noise'])==(assay,length,noise)]
                print(length,noise,'cycle',[r['cycle_reject'] for r in block],'swap',[r['swap_reject'] for r in block],
                      'valid',[r['valid'] for r in block])
