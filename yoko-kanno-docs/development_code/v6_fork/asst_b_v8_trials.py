"""One A-only tracker screen, then one test per frozen alternative."""
import sys
import json
import csv
import numpy as np
import soundfile as sf
mode = sys.argv[-1]
import asst_b_v8_latest as live
import asst_b_audio3 as stats
from asst_b_v8_opening import valid,load
s,a = live.s,live.a
orig = dict(s.tracker.PARAMS)
extra_cols = [5,6,12,13,19,20,28,29,37,38,46,47]
configs = {
    'fast': [dict(lam_fast=7.5,fast_cap=4.),dict(lam_fast=4.,fast_cap=2.)],
    'skip': [dict(skip_base=.85,skip_note=.55),dict(skip_base=.35,skip_note=.25)],
    'chord': [dict(gamma=.35,unexp_pen=.8),dict(gamma=.65,unexp_pen=.35)],
    'tempo': [dict(tempo_alpha=.35,tau0=.04),dict(tempo_alpha=.13,tau0=.09)],
    'quiet': [dict(pi_prior=.03,step_cost=.1),dict(pi_prior=.08,step_cost=.4)],
}

def changed(key,d,act,r,path,source):
    f,on,P,O = (d[n] for n in ('f','on','P','O'))
    x,k = s.features(on,O,path,f,s.snap(path,on)[f+1])
    change = np.where(r[2]!=k)[0]
    z = r[1][:,102:].copy()
    if len(change):
        audio,sr = sf.read(source,dtype='f',always_2d=True)
        wave = audio.mean(1)
        ix = f[change].clip(0)
        z[change] = np.column_stack([a.recent(wave,sr,ix,k[change],P,O),a.recent(wave,sr,ix+2,k[change],P,O)[:,extra_cols]])
    x = np.column_stack([x,s.evidence(act,f,k,O,P),z])
    return key,x,k,None,on,d['b'],f

def pred(row,m):
    models,th = m
    return a.decide(row,s.predict([row],models)[0],th)

def track(d,act,params):
    s.tracker.PARAMS.update(orig)
    s.tracker.PARAMS.update(params)
    return s.tracker.track(act,d['on'],d['P'],d['O'])

def compare(g,options,subset=None):
    m = a.load_model('live')
    for i,(key,d) in enumerate(s.pieces(g)):
        if subset and not subset(i): continue
        act = s.C.asst_c.load_onset_activations('ext',key)[0]
        r = stats.row(key,d,act,d['k'],d['a'],d['f'])
        x = np.column_stack([r[1],np.load(a.work/(key+'.npy')),np.load(a.work/(key+'.live.npy'))[:,extra_cols]])
        assert r[1].shape[1]==102
        r = key,x,*r[2:]
        out = dict(v7=pred(r,m) if g=='A' else np.load(a.work/(key+'.live.pred.npy')))
        for name,params in options.items():
            path = track(d,act,params)
            out[name] = out['v7'] if np.array_equal(path,d['k']) else pred(changed(key,d,act,r,path,a.paths[key]),m)
        cat,floor = s.causes(d)
        floor[d['f']<0] = abs(d['on'][0]-d['b'][d['f']<0])
        yield stats.record(g,key,d,out,cat,floor)

def report(rows,names):
    n = sum(r['n'] for r in rows)
    print('pieces',len(rows),'onsets',n)
    for name in names:
        print(name,sum(r[name] for r in rows)/n,'lost',sum(r[name+'_worst']>1 for r in rows))

if mode=='screen':
    options = {k+str(j):v for k,variants in configs.items() for j,v in enumerate(variants)}
    rows = list(compare('A',options,lambda i:i%8==0))
    stats.save(rows,'asst_b_v8_screen.csv')
    report(rows,['v7',*options])
    def rank(name):
        return sum(r[name+'_worst']>1 for r in rows),sum(r[name] for r in rows)
    selected = {k:variants[min(range(2),key=lambda j:rank(k+str(j)))] for k,variants in configs.items()}
    print('frozen options',selected)
    (a.work/'trial.json').write_text(json.dumps(selected))

if mode in ('fullA','trialtest'):
    selected = json.loads((a.work/'trial.json').read_text())
    for g in (['A'] if mode=='fullA' else ['B','odd']):
        rows = list(compare(g,selected))
        stats.save(rows,f'asst_b_v8_trials_{g}.csv')
        report(rows,['v7',*selected])

if mode=='trialci':
    selected = json.loads((a.work/'trial.json').read_text())
    rows = []
    for g in ('B','odd'):
        with open(f'asst_b_v8_trials_{g}.csv') as fp:
            rows.extend(csv.DictReader(fp))
    print('Reference column v7 = delivered-hop model')
    stats.summary(rows,['v7',*selected])
