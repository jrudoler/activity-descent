"""Test field-response geometry under a cerebellar pathway intervention."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np

ARCHIVE_SHA = 'f0c8c646a6da0548be7532047900cee2e37ef83ae496cd62a4006427f5c77411'


def data_array(archive, figure, filename):
    with ZipFile(io.BytesIO(archive.read(f'Source Data zipped/Figure {figure}.zip'))) as inner:
        path, = [name for name in inner.namelist() if name.endswith('/'+filename) and '__MACOSX' not in name]
        return np.load(io.BytesIO(inner.read(path)), allow_pickle=False)


def workbook(archive,sheet_name):
    ns = {'s':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
    with ZipFile(io.BytesIO(archive.read('Source Data zipped/SourceData_NCOMMS-24-48291.xlsx'))) as x:
        labels = [''.join(e.itertext()) for e in ET.fromstring(x.read('xl/sharedStrings.xml')).findall('s:si',ns)]
        sheets = ET.fromstring(x.read('xl/workbook.xml')).findall('.//s:sheet',ns)
        sheet, = [s for s in sheets if s.get('name')==sheet_name]
        rid=sheet.attrib['{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id']
        relationship,=[rel for rel in ET.fromstring(x.read('xl/_rels/workbook.xml.rels')) if rel.get('Id')==rid]
        target=relationship.attrib['Target']
        root=ET.fromstring(x.read(target.lstrip('/') if target.startswith('/') else 'xl/'+target))
        values={}
        for cell in root.findall('.//s:c',ns):
            value=cell.findtext('s:v',None,ns)
            if value is not None:
                values[cell.get('r')]=labels[int(value)] if cell.get('t')=='s' else float(value)
        return values


def auc(pos,neg):
    diffs=pos[:,None]-neg
    return float(np.mean((diffs>0).astype(float)+.5*(diffs==0)))


def gain(source,target):
    return max(0.,float(source@target/(source@source)))


def reduced_rank(vectors):
    """Fit both conditions jointly in the best single direction with nonnegative relative gain."""
    if vectors[0]@vectors[1] <= 0:
        keep=np.linalg.norm(vectors,axis=1).argmax()
        fitted=np.zeros_like(vectors)
        fitted[keep]=vectors[keep]
        return fitted
    axis=np.linalg.svd(vectors,full_matrices=False)[2][0]
    return (vectors@axis)[:,None]*axis


def field_contrast(x):
    # Source notebook row order: control, HFS, FF, FF+HFS.
    null,field=x[:2],x[2:]
    delta=field.mean(1)-null.mean(1)
    norms=np.linalg.norm(delta,axis=1)
    angle=np.rad2deg(np.arccos(np.clip(delta[0]@delta[1]/np.prod(norms),-1.,1.)))
    alpha=gain(delta[0],delta[1])
    summary=dict(norm=norms.tolist(),angle=float(angle),block_gain=alpha,
                 block_unexplained_fraction=float(np.linalg.norm(delta[1]-alpha*delta[0])**2/norms[1]**2))
    indices=np.arange(x.shape[1])
    for name,first in [('interleaved',indices%2==0),('contiguous',indices<len(indices)//2)]:
        cv=[]
        for train in (first,~first):
            test=~train
            a=field[:,train].mean(1)-null[:,train].mean(1)
            b=field[:,test].mean(1)-null[:,test].mean(1)
            rank_one=reduced_rank(a)
            separation=np.array([[auc(field[j,test]@a[i],null[j,test]@a[i]) for j in range(2)] for i in range(2)])
            cv.append((separation,np.sum((rank_one-b)**2),np.sum((a-b)**2),np.sum(b*b)))
        scores,one,full,baseline=(np.mean(k,axis=0) for k in zip(*cv))
        summary[name]=dict(auc_axis_by_context=scores.tolist(),one_axis_relative_error=one/baseline,
                           two_axes_relative_error=full/baseline)
    return summary


def targets(x, order=None):
    order=np.arange(8) if order is None else np.asarray(order)
    source, observed=x[:8],x[8:]
    delta=observed-source
    angles=2*np.pi*order/8
    design=np.column_stack([np.ones(8),np.cos(angles),np.sin(angles)])
    preds={k:[] for k in ['identity','offset','scalar','harmonic']}
    for i in range(8):
        train=np.arange(8)!=i
        center=source[train].mean(0)
        sx=source[train]-center
        hy=observed[train]-observed[train].mean(0)
        scale=gain(sx.ravel(),hy.ravel())
        coef=np.linalg.lstsq(design[train],delta[train],rcond=None)[0]
        preds['identity'].append(source[i])
        preds['offset'].append(source[i]+delta[train].mean(0))
        preds['scalar'].append(observed[train].mean(0)+scale*(source[i]-center))
        preds['harmonic'].append(source[i]+design[i]@coef)
    denominator=np.sum(delta**2)
    return {k:float(np.sum((np.array(y)-observed)**2)/denominator) for k,y in preds.items()}


def run(path):
    assert hashlib.sha256(path.read_bytes()).hexdigest()==ARCHIVE_SHA
    with ZipFile(path) as archive:
        four={}
        for name,size,windows in [('preparation',3000,[(2700,3000),(2550,2850),(2400,2700)]),
                                  ('movement',3400,[(3100,3400)])]:
            a=data_array(archive,4,f'neur_states_4cond_{name}.npy')
            assert a.shape==(80,size,3) and np.isfinite(a).all()
            for start,end in windows:
                four[f'{name}_{start-3000}_{end-3000}']=field_contrast(a[:,start:end].mean(1).reshape(4,20,3))
        a=data_array(archive,3,'neur_states_CONT8HFS8.npy')
        assert a.shape==(16,4001,10) and np.isfinite(a).all()
        variations={}
        # Cue at 1400, Go at 2000. Keep a boundary buffer for temporal smoothing.
        for name,start,end in [('pre_cue',950,1250),('pre_go',1700,2000),('earlier_delay',1550,1850)]:
            x=a[:,start:end].mean(1)
            variations[name]={str(d):targets(x[:,:d]) for d in (3,10)}
        response=workbook(archive,'Figure 2ABD')
        learn=workbook(archive,'Figure1F')
        assert response['B2'].lower().startswith('error sens') and response['B6']=='Retention factor'
        assert learn['B3']=='Learning index' and learn['K3']=='Learning index'
        behavior=dict(sensitivity=[response['C3'],response['C4']],retention=[response['C7'],response['C8']],
                      early_index_fourth_bin=[learn['B7'],learn['E7']],max_index_fourth_bin=[learn['H7'],learn['K7']])
        with ZipFile(io.BytesIO(archive.read('Source Data zipped/Figure 4.zip'))) as inner:
            csv_name,=[n for n in inner.namelist() if n.endswith('/NF_FF_acc.csv') and '__MACOSX' not in n]
            acc={}
            for row in csv.DictReader(io.StringIO(inner.read(csv_name).decode())):
                key=row['Condition']+'_'+row['Time']
                acc.setdefault(key,[]).append(float(row['Accuracy']))
            accuracy={key:dict(mean=float(np.mean(v)),n_splits=len(v)) for key,v in acc.items()}
        return dict(field_contrasts=four,eight_targets=variations,behavior=behavior,published_classification=accuracy)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('archive',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    data=run(args.archive)
    args.output.write_text(json.dumps(data,indent=2)+'\n')
    print(json.dumps(data,indent=2))
