"""Audit the largest mass contribution from saved reports, with no follower imports."""
import csv,json
from pathlib import Path
import numpy as np
h=Path(__file__).resolve().parent
models=['v6','v7','stamp','v8']
with (h/'asst_b_sealed2_audio.csv').open() as fp:
    rows=list(csv.DictReader(fp))
r=max(rows,key=lambda r:float(r['v8_mass']))
key=r['key']
manifest=json.loads((h.parent/'sealed2/manifest.json').read_text())
m=next(r for r in manifest['recordings'] if r['key']==key)
print(key,m['flags'],m['gt_audit'])
with np.load(h/'asst_b_sealed2_paths'/(key+'.npz')) as file:
    wp,gt=file['wp'],file['gt']
t,b=gt[np.argsort(gt[:,0],kind='stable')].T
pred=wp[np.searchsorted(wp[:,0],t,'right')-1,1:]
e=abs(pred[:,-1]-b)
print('proportion of v8 absolute error mass',e.sum()/sum(float(r['v8_mass']) for r in rows))
print('time and label range',t.min(),t.max(),b.min(),b.max())
print('counts and mass',[(i,int((e>=i).sum()),float(e[e>=i].sum())) for i in [1,10,50,100,500,1000]])
for j,k in enumerate(models):
    ix=np.flatnonzero(abs(pred[:,j]-b)>=500)
    print(k,'count, first/last, median signed gap, consecutive',len(ix),t[ix[0]],t[ix[-1]],np.median(pred[ix,j]-b[ix]),np.all(np.diff(ix)==1))
print('t gt v6 v7 stamp v8 near jump and return')
print(np.column_stack([t,b,pred])[np.r_[ix[0]-1:ix[0]+2,ix[-1]-1:ix[-1]+2]].round(5))
print('all annotations retained in primary results. Diagnostic only: removal of highest-mass recording, MAE v6 v7 stamp v8')
sub=[r for r in rows if r['key']!=key]
print([sum(float(r[k+'_mass']) for r in sub)/sum(int(r['n']) for r in sub) for k in models])
print('all-data differences in absolute beat mass, v8 minus v7')
for ds in ['bpsd','musicnet','pooled']:
    sub=[r for r in rows if ds in ('pooled',r['dataset'])]
    print(ds,sum(float(r['v8_mass'])-float(r['v7_mass']) for r in sub))
