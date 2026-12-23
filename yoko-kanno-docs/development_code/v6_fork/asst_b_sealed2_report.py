"""Summarize and cross-check cached predictions only. Never imports a follower."""
from pathlib import Path
import csv
import hashlib
import json
import numpy as np

h=Path(__file__).resolve().parent
name='asst_b_sealed2_audio'
source=h/(name+'.csv')
models=('v6','v7','stamp','v8')
manifest=json.loads((h.parent/'sealed2/manifest.json').read_text())
usable={r['key']:r for r in manifest['recordings'] if r['key'] in manifest['usable_keys']}
with source.open() as fp:
    rows=list(csv.DictReader(fp))
assert len(rows)==len(usable)==108 and set(usable)=={r['key'] for r in rows}
assert (h/(name+'.log')).read_text().count('sealed pass complete')==1
for row in rows:
    entry=usable[row['key']]
    assert entry['canonical_comp']==row['canonical_comp'] and entry['dataset']==row['dataset']
    with np.load(h/'asst_b_sealed2_paths'/(row['key']+'.npz')) as file:
        gt,wp=file['gt'],file['wp']
    assert len(gt)==int(row['n'])==entry['gt_quality']['n_gt_primary']
    indices=np.searchsorted(wp[:,0],gt[:,0],side='right')-1
    assert min(indices)>=0
    err=abs(wp[indices,1:]-gt[:,1:2])
    meter=json.loads((h.parent/'sealed2'/entry['files']['meter']).read_text())
    factors=np.ones(len(gt))
    for j,c in enumerate(meter['changes']):
        mask=(gt[:,1]>=c['start_score_beat']) if j else np.ones(len(gt),bool)
        factors[mask]=c['denominator_notes_per_beat']
    order=np.argsort(gt[:,0],kind='stable')
    times=gt[order,0]
    track=(err/factors[:,None])[order]
    starts=np.unique(times,return_index=True)[1]
    ends=np.searchsorted(times,times[starts]+30.,side='right')
    stop=np.flatnonzero(ends==len(gt))[0]+1
    devs=np.array([np.median(track[l:r],axis=0) for l,r in zip(starts[:stop],ends[:stop])])
    for j,m in enumerate(models):
        assert np.isclose(err[:,j].sum(),float(row[m+'_mass']),rtol=1e-12)
        assert np.isclose(err[:,j].mean(),float(row[m+'_mae']),rtol=1e-12)
        assert (err[:,j]<=.1).sum()==int(row[m+'_hits'])
        assert (devs[:,j]>1).sum()==int(row[m+'_failed_windows'])
        assert (devs[:,j].max()<=1)==bool(int(row[m+'_tracked']))
        assert devs[:,j].max()==float(row[m+'_worst30'])
print('Verified all cached metrics, including window failures, for',len(rows),'recordings x',len(models))
print('CSV SHA256',hashlib.sha256(source.read_bytes()).hexdigest())

def groups(sub,unit):
    labels={}
    for r in sub:
        data=[1,int(r['n'])]
        for m in models:
            data.extend(float(r[m+'_'+field]) for field in ('tracked','mass','hits'))
        k=r[unit]
        labels[k]=labels.get(k,0)+np.array(data)
    mat=np.array(list(labels.values()))
    n=len(mat)
    draws=np.random.default_rng(42).multinomial(n,np.full(n,1/n),size=10000)
    total=np.vstack([np.ones(n),draws])@mat
    return n,total[:,:2],total[:,2:].reshape(-1,len(models),3)

results=[]
intervals=[]
worst=[]
lost=[]
for g in ('bpsd','musicnet','pooled'):
    sub=[r for r in rows if g in ('pooled',r['dataset'])]
    for unit in ('key','canonical_comp'):
        n,sizes,v=groups(sub,unit)
        tr=v[:,:,0]/sizes[:,0,None]
        mae=v[:,:,1]/sizes[:,1,None]
        acc=v[:,:,2]/sizes[:,1,None]
        print(g,unit,n,'labels',int(sizes[0,1]))
        if unit=='key':
            for j,m in enumerate(models):
                results.append(f'| {g} | {m} | {int(v[0,j,0])}/{len(sub)} | {int(sizes[0,1]):,} | {mae[0,j]:.6f} | {100*acc[0,j]:.3f}% | {v[0,j,1]:,.2f} |')
                print(results[-1])
        def ci(a):
            lo,hi=np.quantile(a[1:],[.025,.975])
            return f'{a[0]:+.6f} [{lo:+.6f}, {hi:+.6f}]'
        for i in (1,0,2):
            line=f'| {g} | {models[i]} − v8 | {"recording" if unit=="key" else "composition"} | {ci(mae[:,i]-mae[:,-1])} | {ci(100*(acc[:,i]-acc[:,-1]))} | {ci(100*(tr[:,i]-tr[:,-1]))} |'
            intervals.append(line)
            print(line)
    for field in ('mass','mae'):
        top=sorted(sub,key=lambda r:-float(r['v8_'+field]))[:5]
        for j,r in enumerate(top,1):
            worst.append(f'| {g} | {field.upper()} | {j} | `{r["key"]}` | {int(r["n"]):,} | {float(r["v8_mass"]):,.2f} | {float(r["v8_mae"]):.6f} | {float(r["v8_worst30"]):.4f} | {"yes" if int(r["v8_tracked"]) else "no"} |')
            print(worst[-1])
for r in rows:
    if any(not int(r[m+'_tracked']) for m in models):
        lost.append(f'| `{r["key"]}` | '+ ' | '.join(f'{float(r[m+"_worst30"]):.5f}' for m in models)+' |')
        print('lost',lost[-1])

sections=['''## Primary results

Every usable recording contributes to the error and accuracy columns, including tracking failures. Each primary annotation receives equal weight.

| Dataset | Method | Tracked | Annotations | MAE | Acc@0.1 | Error mass |
|---|---|---:|---:|---:|---:|---:|''',*results,
''' 
## Paired 95% intervals

Each difference is the named comparator minus v8. Positive MAE means v8 reduced error. Negative accuracy or tracking differences mean v8 improved those rates. Rate differences are percentage points. The bootstrap draws whole recordings or canonical compositions with replacement, using identical weights across models, then recomputes pooled metrics. There are 10,000 draws per dataset and unit, NumPy seed 42, percentile limits. A pooled composition draws its recordings across both datasets together. The small number of BPSD clusters limits precision. Degenerate intervals describe only the observed sample.

| Dataset | Difference | Resampling | MAE in beats | Acc@0.1 in pp | Tracking in pp |
|---|---|---|---:|---:|---:|''',*intervals,
''' 
## Five worst v8 recordings

MASS ranks by total contribution to the error numerator. MAE ranks by average error within the recording. The worst 30 s median uses musical beats.

| Dataset | Rank by | Rank | Recording | N | Error mass | MAE | Worst 30 s | Tracked |
|---|---|---:|---|---:|---:|---:|---:|---|''',*worst]
if lost:
    sections.extend(['''
## Recordings lost by any version

Worst 30 s medians are shown in musical beats. Failure is strictly above one.

| Recording | v6 | v7 | stamp | v8 |
|---|---:|---:|---:|---:|''',*lost])
(h/(name+'.md')).write_text((h/'asst_b_sealed2_protocol.md').read_text()+'\n'+'\n'.join(sections)+'\n')
