"""Compare two sources of the same displayed cursor-to-target error in Tsay et al."""
import argparse
import csv
from collections import defaultdict
from math import isfinite
from pathlib import Path

import numpy as np


def analyze(path):
    cells = defaultdict(list)
    with path.open() as f:
        for row in csv.DictReader(f):
            clamp, target = int(row['clamp_size']), int(row['tgt_jump_size'])
            # The authors supply the next-trial hand-angle difference in degrees.
            if row['Hand_Diff'] in ('NA', ''):
                continue
            delta = float(row['Hand_Diff'])
            if isfinite(delta):
                cells[int(row['SN']), clamp, target].append(delta)
    paired = []
    for subject in sorted({k[0] for k in cells}):
        def med(clamp, target):
            return np.median(cells[subject, clamp, target])
        # Positive means correction toward the final target relative to the cursor.
        cursor = (med(-4,0) - med(4,0))/2
        jump = (med(0,4) - med(0,-4))/2
        # Identical cursor and final target positions, with a sensory discrepancy.
        hit = (med(-4,-4)-med(4,4))/2
        paired.append([cursor,jump,cursor-jump,hit])
    effects = np.array(paired)
    rng = np.random.default_rng(2147)
    boot = effects[rng.integers(len(effects),size=(10000,len(effects)))].mean(1)
    print('source,participants,mean_deg,bootstrap_low,bootstrap_high')
    for j, name in enumerate(['cursor_only','target_only','paired_difference','target_on_cursor']):
        print(name,len(effects),effects[:,j].mean(),*np.quantile(boot[:,j],[.025,.975]),sep=',')


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('csv',type=Path)
    analyze(parser.parse_args().csv)
