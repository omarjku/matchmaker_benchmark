"""Small alternative causal decisions on a frozen set of probabilities."""
import csv
import json
import sys
import numpy as np
mode = sys.argv[-1]
import asst_b_v8_latest as l
import asst_b_audio3 as stats
from asst_b_v8_opening import seed,repeat_pitches,validrow
a,s = l.a,l.s

# Candidate thresholds / mixture weights for A selection only.
grid = dict(blend=[.1,.3,.5], chord=[.03,.08,.15], early=[.05,.10,.20],
            uncertain=[.01,.04,.10], density=[-.05,.05,.10], ordinal=[.5,1.])

def variants(r,p,q,cut,options):
    _,x,k,y,on,b,f = r
    prior = x[:,1,None]>np.arange(-1,4)
    latest = x[:,-8:].reshape(len(k),4,2).max(2)
    strength = latest / np.maximum(.01,x[:,-12:-10].max(1)[:,None])
    # Difference in strength across each potential score transition.
    contrast = np.zeros_like(p)
    contrast[:,1:4] = np.diff(strength,axis=1)
    # Enforce ordinal consistency by pooling upper and lower running envelopes.
    ordered = .5*(np.minimum.accumulate(p,1)+np.maximum.accumulate(p[:,::-1],1)[:,::-1])
    dense = np.clip((x[:,10]-.25)*2,-1,1)[:,None]
    yield 'ref',a.decide(r,p,cut)
    for name,weights in options.items():
        for w in weights:
            if name=='blend':
                prob = p*(1-w)+q*w
            elif name=='chord':
                prob = p+w*contrast
            elif name=='early':
                # Require stronger evidence to advance just after a multi-event jump.
                prob = p-w*((x[:,0]<.06)&(x[:,20]>1))[:,None]
            elif name=='uncertain':
                prob = np.where(abs(p-cut)<w,prior,p)
            elif name=='density':
                prob = p-w*dense
            elif name=='ordinal':
                prob = p*(1-w)+ordered*w
            yield name+str(w),a.decide(r,prob,cut)

def run(g,options,decisions=variants):
    m,cut = a.load_model('live')
    other,_ = a.load_model('causal')
    guard,level = json.loads((a.work/'seed.json').read_text())
    for r,(key,d) in zip(l.rows(g),s.pieces(g)):
        assert r[0]==key
        post = None
        if len(repeat_pitches(d['P'],d['O'])):
            d['act'] = s.C.asst_c.load_onset_activations('ext',key)[0]
            act = seed(d,level)
            if act is not d['act']:
                path = s.tracker.track(act,d['on'],d['P'],d['O'])
                r = validrow(a.paths[key],d,path)
                f = d['f']
                first, = np.where(path==0)
                if guard and len(first):
                    post = (f>=first[0]+10)&(np.maximum.accumulate(path)[f.clip(0)]==0)
        x = r[1]
        p = np.column_stack([tree.predict_proba(x)[:,1] for tree in m])
        q = np.column_stack([tree.predict_proba(x[:,:-12])[:,1] for tree in other])
        result = dict(decisions(r,p,q,cut,options))
        if post is not None:
            for v in result.values():
                v[post] = np.maximum(v[post],d['on'][1])
        if g!='A':
            assert np.array_equal(result['ref'],np.load(a.work/(key+'.seed.npy')))
        result['v7'] = result.pop('ref')
        cat,floor = s.causes(d)
        floor[d['f']<0] = abs(d['on'][0]-d['b'][d['f']<0])
        yield stats.record(g,key,d,result,cat,floor)

if mode=='postfit':
    rows = list(run('A',grid))
    stats.save(rows,'asst_b_v8_post_A.csv')
    def score(name):
        return sum(r[name+'_worst']>1 for r in rows),sum(r[name] for r in rows)/sum(r['n'] for r in rows)
    print('A v8 baseline',score('v7'))
    for r in rows:
        if r['v7_worst']>1: print('lost',r['key'],r['v7_worst'])
    options = {}
    for name,weights in grid.items():
        ranking = sorted((score(name+str(w)),w) for w in weights)
        print(name,ranking)
        options[name] = [ranking[0][1]]
    (a.work/'post.json').write_text(json.dumps(options))
    print('frozen',options)
if mode=='posttest':
    options = json.loads((a.work/'post.json').read_text())
    for g in ('B','odd'):
        rows = list(run(g,options))
        stats.save(rows,f'asst_b_v8_post_{g}.csv')
        print('scored',g,len(rows))
if mode=='postci':
    options = json.loads((a.work/'post.json').read_text())
    rows = []
    for g in ('B','odd'):
        with open(f'asst_b_v8_post_{g}.csv') as fp:
            rows.extend(csv.DictReader(fp))
    print('v7 column refers to v8 with startup rule')
    stats.summary(rows,['v7']+[k+str(v[0]) for k,v in options.items()])
