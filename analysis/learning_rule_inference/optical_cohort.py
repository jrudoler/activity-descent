"""Test prospective optical credit assignment using public single-target BCI sessions."""
import argparse
import csv
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

import numpy as np
from numcodecs import get_codec
from scipy.stats import spearmanr

BUCKET = 'https://aind-open-data.s3.us-west-2.amazonaws.com/'
DFF = 'processing/processed/dff/dff'


class Session:
    def __init__(self, root, name, version):
        self.name = name
        self.url = BUCKET + version + name + '_behavior_nwb/'
        self.cache = root/'cache'/name
        self.cache.mkdir(parents=True, exist_ok=True)
        self.meta = json.loads(self.fetch('.zmetadata'))['metadata']
        self.rate = float(self.meta[DFF+'/starting_time/.zattrs']['rate'])
        self.shape = self.meta[DFF+'/data/.zarray']['shape']

    def fetch(self, key):
        path = self.cache/key
        if path.exists():
            return path.read_bytes()
        path.parent.mkdir(parents=True,exist_ok=True)
        for attempt in range(4):
            try:
                with urlopen(self.url+key,timeout=45) as response:
                    result = response.read()
                break
            except HTTPError as exc:
                if exc.code < 500 or attempt == 3:
                    raise
            except (URLError, TimeoutError):
                if attempt == 3:
                    raise
            time.sleep(1+attempt)
        temp = path.with_suffix('.part-'+path.name.replace('.','_'))
        temp.write_bytes(result)
        temp.replace(path)
        return result

    def chunk(self, key, indices):
        meta = self.meta[key+'/.zarray']
        indices = meta.get('dimension_separator','.').join(map(str,indices))
        data = self.fetch(key+'/'+indices)
        if meta['compressor']:
            data = get_codec(meta['compressor']).decode(data)
        if meta.get('filters'):
            raise ValueError('unexpected filtered numerical array: '+key)
        return np.frombuffer(data,dtype=meta['dtype']).reshape(meta['chunks'],order=meta['order'])

    def column(self, table, key):
        key = 'stimulus/presentation/'+table+'/'+key if table else key
        meta = self.meta[key+'/.zarray']; size, = meta['shape']; step, = meta['chunks']
        return np.concatenate([self.chunk(key,[i]) for i in range(math.ceil(size/step))])[:size]

    def dff(self, frames, columns):
        frames, columns = np.array(frames), np.array(columns)
        assert frames.min()>=0 and frames.max()<self.shape[0]
        assert columns.min()>=0 and columns.max()<self.shape[1]
        h,w = self.meta[DFF+'/data/.zarray']['chunks']
        result = np.empty((len(frames),len(columns)), dtype=np.float32)
        def read(pair):
            i,j = pair
            x,y = np.flatnonzero(frames//h==i),np.flatnonzero(columns//w==j)
            block = self.chunk(DFF+'/data',[i,j])
            result[np.ix_(x,y)] = block[np.ix_(frames[x]%h,columns[y]%w)]
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(read,[(i,j) for i in np.unique(frames//h) for j in np.unique(columns//w)]))
        return result


def corr(a,b):
    a,b = np.asarray(a),np.asarray(b)
    take = np.isfinite(a) & np.isfinite(b)
    if take.sum()<3 or min(np.ptp(a[take]),np.ptp(b[take]))==0:
        return np.nan
    return spearmanr(a[take],b[take]).statistic


def write_rows(path,rows):
    if not rows:
        return
    temp=path.with_suffix('.tmp')
    with temp.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    temp.replace(path)


def analyze(s, require_timed_reward=False):
    def col(group,key): return s.column(group,key)
    cn_ids = np.unique(col('Trials','closest_roi'))
    if len(cn_ids)!=1 or cn_ids[0]<0:
        return {'reason':'conditioned cell varies or is missing'}, []
    cn=int(cn_ids[0]); t=col('Trials','start_frame'); stop=col('Trials','stop_frame'); go=col('Trials','go_cue'); reward=col('Trials','reward_time')
    ps=col('PhotostimTrials','start_frame'); targets=col('PhotostimTrials','closest_roi'); dur=col('PhotostimTrials','duration')
    loc=np.column_stack([col('PhotostimTrials',k) for k in ('laser_x','laser_y')]); cn_pos=np.array([np.median(col('Trials',k)) for k in ('conditioned_neuron_x','conditioned_neuron_y')])
    region_ids = col(None,DFF+'/rois'); assert len(set(region_ids))==len(region_ids); lookup={r:i for i,r in enumerate(region_ids)}
    frames=lambda seconds: int(round(seconds*s.rate))
    pre=(ps<t.min()); direct=targets==cn; last_direct=np.r_[False, direct[:-1]&pre[:-1]]
    use=pre & ~last_direct & (ps>=frames(.4)) & (dur<=.12) & (ps+frames(.5)<t.min()) & (targets>=0)
    stats=dict(reason='ok',conditioned_cell=cn,trials=len(t),pre_pulses=int(pre.sum()),hz=s.rate)
    if not use.any():return {**stats,'reason':'no eligible pretraining pulses'},[]
    starts=ps[use]; ids=targets[use]; xy=loc[use]; scale=frames(.2)
    offsets=np.arange(-frames(.4),frames(.5)); times=starts[:,None]+offsets
    unique,inv=np.unique(times,return_inverse=True); trace=s.dff(unique,[lookup[cn]])[:,0][inv.reshape(times.shape)]
    def w(lo,hi):return np.mean(trace[:, (offsets>=frames(lo))&(offsets<frames(hi))],axis=1)
    base=w(-.2,0); responses=np.column_stack([w(.12,.42)-base,w(.2,.5)-base,base-w(-.4,-.2)])
    cell_rows=[]
    for g in sorted(set(ids)):
        ix=ids==g; sample=responses[ix]; valid=np.isfinite(sample).all(axis=1); sample=sample[valid]; n=len(sample)
        if g==cn:
            stats['direct_dff']=float(np.median(sample[:,0])) if n else None
            continue
        if n<10 or g not in lookup:continue
        a,b = sample[:n//2].mean(0),sample[-(n//2):].mean(0)
        dist=float(np.median(np.linalg.norm(xy[ix]-cn_pos,axis=1)))
        cell_rows.append(dict(roi=int(g),repeats=n,distance=dist,influence=sample[:,0].mean(),a=a[0],b=b[0],delayed_a=a[1],delayed_b=b[1],placebo_a=a[2],placebo_b=b[2]))
    stats['cells']=len(cell_rows)
    if len(cell_rows)<10:return {**stats,'reason':'fewer than ten eligible indirect cells'},[]
    def v(k):return np.array([r[k] for r in cell_rows])
    far=v('distance')>=np.quantile(v('distance'),.25)
    stats.update(reliability=corr(v('a'),v('b')),far_reliability=corr(v('a')[far],v('b')[far]),delayed_reliability=corr(v('delayed_a'),v('delayed_b')),placebo_reliability=corr(v('placebo_a'),v('placebo_b')))
    # Use actual go and reward times relative to each trial. Verify units by requiring
    # a finite go within its own recording. Missing reward timestamps are ambiguous.
    valid_go=np.isfinite(go)&(go>=0)&(go<=(stop-t)/s.rate)
    ix=np.flatnonzero(valid_go); cue=t[ix]+np.rint(go[ix]*s.rate).astype(int)
    end=cue+frames(.65); keep=(end<=stop[ix]) & (~np.isfinite(reward[ix]) | (reward[ix]<0) | (reward[ix]>go[ix]+.65)) & (cue+frames(.15)>=t[ix]+frames(.15))
    if require_timed_reward:
        keep &= np.isfinite(reward[ix]) & (reward[ix] > go[ix]+.65) & (reward[ix] <= (stop[ix]-t[ix])/s.rate)
    ix,cue=ix[keep],cue[keep]; n=len(t)//3
    early=np.flatnonzero(ix<n); late=np.flatnonzero(ix>=len(t)-n)
    stats.update(early_trials=len(early),late_trials=len(late))
    if min(len(early),len(late))<6:return {**stats,'reason':'fewer than six matched trials per third'},[]
    baseline=t[ix,None]+np.arange(frames(.15)); response=cue[:,None]+np.arange(frames(.15),frames(.65)); indices=np.concatenate([baseline,response],axis=1)
    timeline,inv=np.unique(indices,return_inverse=True); columns=[lookup[int(g)] for g in v('roi')]+[lookup[cn]]; d=s.dff(timeline,columns)[inv.reshape(indices.shape)]
    delta=d[:,baseline.shape[1]:].mean(1)-d[:,:baseline.shape[1]].mean(1)
    a1,a2=early[::2],early[1::2]; l1,l2=late[::2],late[1::2]; changes=delta[late].mean(0)-delta[a2].mean(0)
    pattern1=delta[l1].mean(0)-delta[a1].mean(0);pattern2=delta[l2].mean(0)-delta[a2].mean(0)
    stats.update(cn_change=changes[-1],endpoint_reliability=corr(pattern1[:-1],pattern2[:-1]),association=corr(v('influence'),changes[:-1]))
    for j,row in enumerate(cell_rows):
        row.update(change=changes[j],early_tuning=delta[a1,j].mean(),coactivity=corr(delta[a1,j],delta[a1,-1]))
    return stats,cell_rows


def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--session',required=True)
    p.add_argument('--timed-only', action='store_true');args=p.parse_args()
    versions=json.loads((args.root/'versions.json').read_text()); name=args.session
    version,=versions[name]; session=Session(args.root,name,version)
    summary,rows=analyze(session, require_timed_reward=args.timed_only)
    out=(args.root/'timed-only' if args.timed_only else args.root)/name;out.mkdir(parents=True, exist_ok=True)
    write_rows(out/'cells.csv',rows)
    with (out/'summary.tmp').open('w') as f:json.dump(summary,f,default=lambda v: v.item(),indent=2)
    (out/'summary.tmp').replace(out/'summary.json'); print(name,summary,flush=True)


if __name__=='__main__':main()
