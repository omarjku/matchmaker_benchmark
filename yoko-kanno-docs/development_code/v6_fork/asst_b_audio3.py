"""One diagnostic replay per frozen intervention. Re-bootstrap from saved summaries."""
import csv, json, pickle, sys
import numpy as np
from pathlib import Path
mode = sys.argv[-1]
import asst_b_audio_sweep as s

work = s.tmp/'followup'
quarantine = set(json.loads((s.team/'gt_quarantine.json').read_text())['keys'])
for split in ('A','B','odd'):
    assert not quarantine.intersection(s.keys(split))
composition = {}
for folder in ('chopin_cleaned','jiang2023','kraisler','benetos2012'):
    with (s.C.EXT/folder/'pairs.csv').open() as fp:
        for r in csv.DictReader(fp):
            pid = r['id'] if folder=='chopin_cleaned' else folder+'/'+r['id']
            composition[pid.replace('/','__')] = r['piece'].removesuffix('_no_repeat').removesuffix('_repeat')

def group(g,key):
    return composition[key] if g=='odd' else key.rsplit('__',1)[0]

def row(key,d,act,path,base,f):
    on,O,P = (d[n] for n in ('on','O','P'))
    x,k = s.features(on,O,path,f,base)
    x = np.column_stack([x,s.evidence(act,f,k,O,P)])
    y = np.searchsorted((on[1:]+on[:-1])/2,d['b'])-k
    return key,x,k,y,on,d['b'],f

def data(g):
    for key,d in s.pieces(g):
        act,events,ref = s.C.load(g,key)
        order = np.lexsort((ref['gt_b'],ref['gt_t']))
        for col in ('t','b'):
            assert np.array_equal(d[col],ref['gt_'+col][order])
        for col,v in zip(('on','P','O'),events):
            assert np.array_equal(d[col],v)
        assert np.all(np.diff(d['t'])>=0) and len(act)==len(d['k'])
        yield key,d,act

def delayed(key,d,act,base,ms):
    f = np.searchsorted(np.arange(len(act))/50 + ms/1000,d['t'],'right')-1
    return row(key,d,act,d['k'],base[f+1],f)

delays = [80,40,0]
def fit_latency():
    rows = {ms:[] for ms in delays}
    for key,d,act in data('A'):
        base = s.snap(d['k'],d['on'])
        for ms in delays:
            rows[ms].append(delayed(key,d,act,base,ms))
    for ms in delays:
        models = s.train(rows.pop(ms))
        with (work/f'lat{ms}.pkl').open('wb') as fp:
            pickle.dump(models,fp)
        print('A frozen',ms)

def evaluate(g):
    with (s.tmp/'k.pkl').open('rb') as fp:
        v7,th = pickle.load(fp)
    assert th==.5
    models = {ms:pickle.loads((work/f'lat{ms}.pkl').read_bytes()) for ms in delays}
    for key,d,act in data(g):
        t,b,f,on = (d[n] for n in ('t','b','f','on'))
        cat,floor = s.causes(d)
        floor[f<0] = abs(on[0]-b[f<0])
        def run(r,m):
            return s.decision(r,s.predict([r],m)[0])
        pred = {'v7':np.load(s.tmp/(key+'.k.npy'))}
        with np.load(work/(key+'.pred.npz')) as saved:
            pred.update(dict(saved))
        pred['GTv7'] = run(row(key,d,act,d['pk'],d['r'],f),v7)
        base = s.snap(d['k'],on)
        for ms in delays:
            r = delayed(key,d,act,base,ms)
            pred[f'fixed{ms}'] = run(r,v7)
            pred[f'refit{ms}'] = run(r,models[ms])
        same = np.diff(f)==0
        for n in ('v7','causal','oracle','GTv7'):
            assert np.all(np.diff(pred[n])[same]==0)
        np.savez(work/(key+'.diag.npz'),**pred)
        yield record(g,key,d,pred,cat,floor)

def record(g,key,d,pred,cat,floor):
    e = np.abs(np.column_stack(list(pred.values()))-d['b'][:,None])
    worst = s.profile(d['t'],e)
    r = dict(split=g,key=key,composition=group(g,key),n=len(cat),floor=floor.sum())
    for i,name in enumerate(pred):
        r[name] = e[:,i].sum()
        r[name+'_worst'] = worst[i]
        r[name+'_hits'] = (e[:,i]<=.1).sum()
    for i,code in enumerate('CXLAHMS'):
        mask = cat==i
        r[code+'_n'] = mask.sum()
        for j,name in enumerate(pred):
            r[code+'_'+name] = e[mask,j].sum()
    return r

def save(rows,path):
    with open(path,'w',newline='') as fp:
        w = csv.DictWriter(fp,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)

def summary(rows,names):
    for g in ('B','odd'):
        records = [r for r in rows if r['split']==g]
        print(g,len(records),'notes',sum(int(r['n']) for r in records))
        def col(key):
            return np.array([float(r[key]) for r in records])
        n = col('n')
        for name in names:
            if name=='floor': continue
            worst = col(name+'_worst')
            print(name,'mae %.8f'%(col(name).sum()/n.sum()),'hits %.7f'%(col(name+'_hits').sum()/n.sum()),
                  'worst %.4f'%worst.max(),'lost',int((worst>1).sum()))
        fields = names+['floor']+[c+'_v7' for c in 'CXLAHMS']
        values = np.column_stack([n]+[col(k) for k in fields])
        for code in 'CXLAHMS':
            print(code,int(col(code+'_n').sum()),'mass',*[round(col(code+'_'+name).sum(),3) for name in names[:4]])
        for unit in ('key','composition'):
            groups = {}
            for r,v in zip(records,values):
                groups[r[unit]] = groups.get(r[unit],0)+v
            m = len(groups)
            print(unit,m,'MAE [CI], v7 minus comparator [CI]')
            weights = np.random.default_rng(42).multinomial(m,np.full(m,1/m),size=10000)
            res = np.vstack([np.ones(m),weights])@np.array(list(groups.values()))
            scores = res[:,1:]/res[:,:1]
            def ci(x):
                return '%.7f [%.7f, %.7f]'%(x[0],*np.quantile(x[1:],[.025,.975]))
            for i,k in enumerate(fields):
                print(k,ci(scores[:,i]),ci(scores[:,0]-scores[:,i]) if i<=len(names) else '')
            if 'oracle' in names:
                print('causal minus oracle',ci(scores[:,1]-scores[:,2]))

if mode=='latency':
    fit_latency()
if mode=='diagnostics':
    for g in ('B','odd'):
        save(list(evaluate(g)),f'asst_b_audio3_{g}.csv')
        print('completed',g)
if mode=='intervals':
    records = []
    for g in ('B','odd'):
        with open(f'asst_b_audio3_{g}.csv') as fp:
            records.extend(csv.DictReader(fp))
    summary(records,['v7','causal','oracle','GTv7']+[p+str(ms) for ms in delays for p in ('fixed','refit')])
