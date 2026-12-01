"""Directional field contrasts in the released animal-specific target-plane data."""
import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .pathway_contrast import ARCHIVE_SHA


def finite_mean(values,axis):
    valid=np.isfinite(values)
    count=valid.sum(axis=axis)
    total=np.nansum(values,axis=axis)
    return np.divide(total,count,out=np.full_like(total,np.nan,dtype=float),where=count>0)


def angles_and_ratio(stats,start,end):
    theta=np.stack([np.stack([stats[t,1,c] for c in (0,1)]) for t in range(start,end)])
    radius=np.stack([np.stack([abs(stats[t,2,c]) for c in (0,1)]) for t in range(start,end)])
    reference=np.stack([np.stack([abs(stats[t,3,c]) for c in (0,1)]) for t in range(start,end)])
    ratio=np.divide(radius,reference,out=np.full_like(radius,np.nan),where=reference>0)
    return theta,ratio


def target_contrast(theta,ratio,threshold):
    valid=np.isfinite(ratio)&(ratio>threshold)&np.isfinite(theta)
    by_slot=finite_mean(np.where(valid,np.sin(theta),np.nan),axis=0)
    result={}
    for name,slots in [('all',slice(None)),('early',slice(0,8)),('late',slice(-8,None))]:
        values=by_slot[...,slots]
        signed=finite_mean(values,axis=-1)
        count=np.isfinite(values).sum(axis=-1)
        signed[count<3]=np.nan
        result[name]=dict(contrast=(signed[:,0]-signed[:,1])/2,counts=count)
    return result


def mask_audit(theta,ratio,targets):
    # Reproduce the exact ordering of each per-sign plotting accumulator.
    th=np.concatenate([theta[:1],theta],axis=0)
    rr=np.concatenate([ratio[:1],ratio],axis=0)
    correct=rr[:,0]>.5
    helper=correct.copy()
    helper[:-1]=rr[:-1,1]>.5
    keep=np.isfinite(th[:,0])
    part=np.array(targets,dtype=int)
    valid=keep[:,:,part,:]
    correct=correct[:,:,part,:]&valid
    helper=helper[:,:,part,:]&valid
    angle=np.take(th[:,0],part,axis=2)
    signed=np.sin(angle)*np.array([1.,-1.])[None,:,None,None]
    return dict(disagreed=int((correct!=helper).sum()),union=int((correct|helper).sum()),
                correct_signed=float(np.mean(signed[correct])),helper_signed=float(np.mean(signed[helper])))


def analyze(path):
    # Only the exact publisher archive is accepted. Its object arrays store numeric NumPy arrays.
    if hashlib.sha256(path.read_bytes()).hexdigest() != ARCHIVE_SHA:
        raise ValueError("Only the verified publisher archive supports numeric object-array loading.")
    analyses={}
    audit={}
    with ZipFile(path) as outer:
        with ZipFile(io.BytesIO(outer.read('Source Data zipped/Figure 4.zip'))) as inner:
            for animal in ('penny','sophie'):
                for order in ('tr','maxdev'):
                    pattern=f'/stats_{animal}_go_validt_{order}_ordering_'
                    name,=[n for n in inner.namelist() if pattern in n and '__MACOSX' not in n]
                    a=np.load(io.BytesIO(inner.read(name)),allow_pickle=True)
                    assert a.shape==(130,5,4)
                    for window,start,end in [('native',80 if animal=='penny' else 50,100 if animal=='penny' else 85),
                                              ('common',55,85)]:
                        theta,ratio=angles_and_ratio(a,start,end)
                        assert theta.shape==(end-start,2,2,8,25)
                        for threshold in (0.,.5):
                            key=(order,window,threshold)
                            analyses.setdefault(key,{})[animal]=target_contrast(theta,ratio,threshold)
                    if order=='tr':
                        theta,ratio=angles_and_ratio(a,50,85)
                        audit[animal]=mask_audit(theta,ratio,[1,2,3,5,6,7])
    rows=[]
    for (order,window,threshold),animals in analyses.items():
        # Identical target support, including early/late availability, avoids
        # changes in target mix masquerading as acquisition in either animal.
        full=np.ones(8,dtype=bool)
        for epochs in animals.values():
            for epoch in epochs.values():
                full &= np.isfinite(epoch['contrast']).all(0)
        for subset,mask in [('matched',full),('interjoint',full & np.isin(np.arange(8),[3,7]))]:
            if not mask.any():
                raise ValueError('no common targets')
            for animal,epochs in animals.items():
                row=dict(order=order,window=window,threshold=threshold,subset=subset,animal=animal,
                         targets=(np.flatnonzero(mask)+1).tolist())
                for epoch,values in epochs.items():
                    row[epoch]=values['contrast'][:,mask].mean(1).tolist()
                    row[epoch+'_per_target']=values['contrast'][:,mask].tolist()
                    row[epoch+'_min_slots']=int(values['counts'][:,:,mask].min())
                rows.append(row)
    return dict(rows=rows,mask_check=audit)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('archive',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    result=analyze(args.archive)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(result['mask_check'])
    for r in result['rows']:
        if r['threshold']==.5 and r['window']=='native':
            print(*[r[k] for k in ('animal','subset','order','targets','all','early','late')])
