"""Audio reporter experiment. Run with argument fit, then score, then summary."""
import csv
import json
import os
import pickle
import sys
import time

import numpy as np
import soundfile as sf
from scipy.fft import rfft
from sklearn.ensemble import HistGradientBoostingClassifier

mode = sys.argv[-1]
import asst_b_audio_sweep as s  # installs the RSS guard and consumes the mode

assert os.getpriority(os.PRIO_PROCESS, 0) >= 10
work = s.tmp / 'followup'
work.mkdir(exist_ok=True)
paths = {r['key']: r['audio'] for name in ('ext','new','pool')
         for r in json.loads((s.C.EXT/f'_runs/{name}_audio.json').read_text())}


def recent(audio, sr, frames, k, P, O):
    """Use 9 spectra, 20 ms apart, ending at or before the timestamp of this report."""
    hop = sr//50
    assert hop*50 == sr
    width = 3*hop
    end = (frames.clip(0)+6)*hop
    win = np.hanning(width).astype('f')
    bins = np.rint(440*2**((np.arange(88)-48)/12)[:,None]*np.arange(1,5)*4096/sr).astype(int)
    # Absolute sample indices. Pad missing samples with silence.
    buf = np.pad(audio,(width+8*hop,max(0,int(end.max())-len(audio))))
    windows = np.lib.stride_tricks.sliding_window_view(buf,width)
    feats=[]
    for i in range(0,len(k),64):
        sl = slice(i,i+64)
        spec = np.abs(rfft(windows[end[sl,None]+hop*np.arange(9)]*win,4096))
        energy = np.log1p(spec[:,:,bins]).mean(3)
        rise = energy[:,2:]-energy[:,:-2]
        flux = np.maximum(0,rise)
        x = [flux.max(2),flux.mean(2)]
        for h in range(4):
            j = (k[sl]+h).clip(0,len(O)-2)
            v = np.zeros_like(flux[:,:,0])
            for m in range((O[j+1]-O[j]).max()):
                ii = np.where(O[j]+m<O[j+1])[0]
                v[ii] = np.maximum(v[ii],flux[ii,:,P[O[j[ii]]+m]])
            x.extend([v,v.max(1,keepdims=True),v.argmax(1)[:,None]])
        feats.append(np.column_stack(x).astype('f'))
    return np.vstack(feats)


def rows(g):
    for key,d in s.pieces(g):
        f,on,O,P,t,b = [d[x] for x in ('f','on','O','P','t','b')]
        x,k = s.features(on,O,d['k'],f,d['a'])
        act = s.C.asst_c.load_onset_activations('ext',key)[0]
        x = np.column_stack([x,s.evidence(act,f,k,O,P)])
        cache = work/(key+'.npy')
        if not cache.exists():
            audio,sr = sf.read(paths[key],dtype='float32',always_2d=True)
            z = recent(audio.mean(1),sr,f,k,P,O)
            del audio
            np.save(cache,z)
        x = np.column_stack([x,np.load(cache)])
        y = np.searchsorted((on[1:]+on[:-1])/2,b)-k
        yield key,x,k,y,on,b,f


if mode=='extract':
    for i,r in enumerate(rows('A')):
        if i%25==0: print('A',i,r[1].shape)


def oracle(row):
    """Time of first GT attack strictly after the latest tracker frame centre."""
    key,x,k,y,on,b,f = row
    with np.load(s.tmp/(key+'.npz')) as file:
        t = file['t']
    centre = f/50
    nxt = np.r_[t,np.inf][np.searchsorted(t,centre,'right')]
    dt = np.minimum(nxt-centre,10)
    return key,np.column_stack([x,dt]).astype('f'),k,y,on,b,f


def train(data, iters):
    x = np.concatenate([r[1] for r in data])
    y = np.concatenate([r[3] for r in data])
    models = []
    for h in range(-1,4):
        model = HistGradientBoostingClassifier(max_iter=iters,max_leaf_nodes=19,min_samples_leaf=55,
                          learning_rate=.10,l2_regularization=2,early_stopping=False,random_state=42)
        models.append(model.fit(x,y>h))
    return models


def decide(row,prob,threshold):
    _,x,k,_,on,_,f = row
    step = (prob>threshold).sum(1)-1
    step = np.where(step==4,np.maximum(step,x[:,1].astype(int)),step)
    return on[np.where(f<0,0,(k+step).clip(0,len(on)-1))]


def select(data):
    comps = sorted(set(r[0].rsplit('__',1)[0] for r in data))[::4]
    dev = [r for r in data if r[0].rsplit('__',1)[0] in comps]
    sub = [r for r in data if r[0].rsplit('__',1)[0] not in comps]
    models = train(sub,130)
    x = np.concatenate([r[1] for r in dev])
    split = np.cumsum([len(r[1]) for r in dev[:-1]])
    probs = [m.staged_predict_proba(x) for m in models]
    scores = []
    for it,p in enumerate(zip(*probs),1):
        if it not in (60,90,130): continue
        pred = np.split(np.stack([v[:,1] for v in p],1),split)
        for th in (.45,.50,.55):
            err = np.concatenate([abs(decide(r,q,th)-r[5]) for r,q in zip(dev,pred)])
            scores.append((float(err.mean()),it,th))
    print('A validation',len(dev),sorted(scores)[:3])
    return min(scores)[1:]


if mode=='fit':
    data = list(rows('A'))
    for label in ('causal','oracle'):
        if label=='oracle': data = list(map(oracle,data))
        it,th = select(data)
        print(label,it,th)
        models = train(data,it)
        with (work/(label+'.pkl')).open('wb') as fp:
            pickle.dump((models,th),fp)
        print('frozen',label)


def load_model(label):
    with (work/(label+'.pkl')).open('rb') as fp:
        return pickle.load(fp)


if mode=='score':
    for g in ('B','odd'):
        data = list(rows(g))
        out = {}
        for label in ('causal','oracle'):
            if label=='oracle': data = list(map(oracle,data))
            models,th = load_model(label)
            out[label] = [decide(r,p,th) for r,p in zip(data,s.predict(data,models))]
        for r,a,b in zip(data,out['causal'],out['oracle']):
            np.savez(work/(r[0]+'.pred.npz'),causal=a,oracle=b)
        print('scored',g,len(data))


def recording(key,d):
    t,b,f,on = [d[x] for x in ('t','b','f','on')]
    fit = np.load(s.tmp/(key+'.k.npy'))
    with np.load(work/(key+'.pred.npz')) as saved:
        pred = np.column_stack([fit,saved['causal'],saved['oracle']])
    # Even perfect knowledge cannot change the output inside a report cell.
    pos,counts = np.unique(f,return_counts=True)
    opt = b.copy()
    opt[f<0] = on[0]
    for i,n in zip(counts.cumsum()-counts,counts):
        if n>1 and f[i]>=0:
            opt[i:i+n] = np.median(b[i:i+n])
        assert (pred[i]==pred[i+n-1]).all()
    e = np.abs(b[:,None]-np.column_stack([pred,opt]))
    stats = {'key':key,'notes':len(t)}
    names = ['fit','causal','oracle','floor']
    worst = s.profile(t,e)
    for i,name in enumerate(names):
        stats[name] = e[:,i].sum()
        stats[name+'_mae'] = e[:,i].mean()
        stats[name+'_worst'] = worst[i]
        stats[name+'_hits'] = (e[:,i]<=.1).sum()
    for ms in (120,220):
        j = np.searchsorted(t,t-ms/1000,'right')-1
        delta = np.maximum(0,b-np.where(j<0,on[0],b[j]))
        for i,name in enumerate(names[:2]):
            lag = np.minimum(delta,np.maximum(0,b-pred[:,i])).sum()
            total = stats[name]
            prefix = name+str(ms)
            stats[prefix+'_lag'] = lag
            stats[prefix+'_other'] = total-lag
            stats[prefix+'_share'] = lag/total if total else ''
    return stats


def summary(data,group):
    def column(name):
        return np.array([r[name] for r in data])
    n = column('notes')
    print(group,len(n),n.sum())
    names = ['fit','causal','oracle','floor']
    sums = np.stack([column(k) for k in names],1)
    weights = np.random.default_rng(42).multinomial(len(n),np.full(len(n),1/len(n)),size=10000)
    weights = np.vstack([np.ones(len(n)),weights])
    mae = (weights@sums)/(weights@n)[:,None]
    def ci(a):
        return '%.7f [%.7f, %.7f]'%(a[0],*np.quantile(a[1:],[.025,.975]))
    for i,name in enumerate(names):
        print(name,ci(mae[:,i]),'worst',column(name+'_worst').max(),
              'acc',column(name+'_hits').sum()/n.sum(),'floor%',sums[:,3].sum()/sums[:,i].sum())
        if i<2:
            for ms in (120,220):
                lag = column(name+str(ms)+'_lag').sum()
                print(ms,lag/n.sum(),(sums[:,i].sum()-lag)/n.sum(),lag/sums[:,i].sum())
    for i,j in [(0,1),(0,2),(1,2),(1,3)]:
        print(names[i],'-',names[j],ci(mae[:,i]-mae[:,j]))


if mode=='summary':
    records = []
    for g in ('B','odd'):
        data = [dict(split=g,**recording(key,d)) for key,d in s.pieces(g)]
        summary(data,g)
        records.extend(data)
    with (s.H/'asst_b_audio2.csv').open('w',newline='') as fp:
        writer = csv.DictWriter(fp,fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
