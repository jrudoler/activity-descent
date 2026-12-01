"""Cross-validate history-based measurements under both calibrated drift regimes."""
import argparse
import csv
from pathlib import Path
import numpy as np


def summarize(root):
    data={}
    for file in sorted(root.glob('history-9*.csv')):
        with file.open() as f:
            for row in csv.DictReader(f):
                key=(row['assay'],int(row['trials']),float(row['drift']),row['rule'])
                seed=int(row['seed'])
                group=data.setdefault(key,{})
                if seed in group:
                    raise ValueError('duplicate seed and condition')
                group[seed]=float(row['cycle_score'])
    rules=('gd','gain_gd','gain_psd','credit_mix','credit_next')
    rows=[]
    indicators={}
    for assay in ('sequential','history','bracketed'):
        for length in (216,432,648):
            def scores(drift,rule,first):
                estimates=data[(assay,length,drift,rule)]
                return np.array([estimates[s] for s in range(first,first+200)])
            threshold=max(np.nanquantile(scores(d,r,931000),.95,method='higher') for d in (0.,.25) for r in rules[:3])
            for drift in (0.,.25):
                for rule in rules:
                    values=scores(drift,rule,941000)
                    indicators[assay,length,drift,rule]=values>threshold
                    rows.append(dict(assay=assay,trials=length,drift=drift,rule=rule,
                                     threshold=threshold,reject=int((values>threshold).sum()),
                                     valid=int(np.isfinite(values).sum()),total=len(values)))
    with (root/'history-summary.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for length in (216,432,648):
        for drift in (0.,.25):
            for assay in ('sequential','history','bracketed'):
                freq=[int(indicators[assay,length,drift,r].sum()) for r in rules]
                print(assay,length,drift,freq)
    for drift in (0.,.25):
        for alternative in ('credit_mix','credit_next'):
            h=indicators['history',648,drift,alternative]
            b=indicators['bracketed',432,drift,alternative]
            s=indicators['sequential',648,drift,alternative]
            print('paired history gains/losses over sequential and bracketed',drift,alternative,
                  [(int(np.sum(h & ~other)),int(np.sum(~h & other))) for other in (s,b)])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    summarize(p.parse_args().root)
