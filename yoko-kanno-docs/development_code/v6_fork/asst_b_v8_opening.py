"""Inspect eligible valid recordings and test repeated-note startup."""
import sys
import json
import numpy as np
import soundfile as sf
from scipy.signal import find_peaks
mode = sys.argv[-1]
import asst_b_audio2 as a
import asst_b_audio3 as stats
s = a.s

def load(r):
    key = r['key']
    assert key in s.C.folds()['valid'] and key not in stats.quarantine
    assert s.audit[key]['verdict'] in ('TRUSTED','REVIEW')
    cached = a.work/(key+'.valid.npz')
    if not cached.exists():
        act,(on,P,O),ref = s.C.load('valid',key)
        t,b = ref['gt_t'],ref['gt_b']
        order = np.lexsort((b,t))
        t,b = t[order],b[order]
        f = np.searchsorted(np.arange(len(act))/50+.12,t,'right')-1
        path = s.tracker.track(act,on,P,O)
        np.savez(cached,act=act,k=path,on=on,P=P,O=O,t=t,b=b,f=f,a=s.snap(path,on)[f+1])
    with np.load(cached) as file:
        return dict(file)

valid = json.loads((s.H.parent/'amt/valid_audio.json').read_text())
if mode=='opening':
    for r in valid:
        if 'op38' not in r['key'] and 'CaoJ03M' not in r['key']: continue
        if s.audit[r['key']]['verdict'] not in ('TRUSTED','REVIEW'): continue
        d = load(r)
        act,on,P,O,t,b,k = [d[x] for x in ('act','on','P','O','t','b','k')]
        print(r['key'],len(b),'first GT',t[:16],b[:16])
        print([(float(on[j]),(P[O[j]:O[j+1]]+21).tolist()) for j in range(18)])
        audio,sr = sf.read(r['audio'],dtype='f',always_2d=True)
        wave = audio.mean(1)
        if 'op38' in r['key']:
            print('rms at start',np.sqrt(np.mean(wave[:sr//50*20].reshape(20,-1)**2,axis=1)))
            print('CNN frame0',act[0].max(),act[:12,P[0]])
            ix = np.union1d(find_peaks(act[:450].max(1),height=.025,distance=4)[0],np.flatnonzero(np.diff(k[:450],prepend=-1)))
            for j in ix:
                print(j/50,'peak',round(float(act[j].max()),4),np.argmax(act[j])+21,'k',k[j],'beat',on[k[j]] if k[j]>=0 else None)

def repeat_pitches(P,O):
    if len(O)<4: return P[:0]
    p = P[:O[1]]
    if any(not np.array_equal(P[O[j]:O[j+1]],p) for j in (1,2)): return P[:0]
    return p

def seed(d,threshold=.05):
    act,P,O = d['act'],d['P'],d['O']
    p = repeat_pitches(P,O)
    if not len(p): return act
    matches, = np.where(act[:6,p].max(1)>=threshold)
    if not len(matches): return act
    j = matches[0]
    if j and d['k'][j-1]>=0: return act
    out = act.copy()
    out[j,p] = np.maximum(.9,act[j,p])
    return out

def validrow(source,d,path):
    on,P,O,b,f = [d[x] for x in ('on','P','O','b','f')]
    audio,sr = sf.read(source,dtype='f',always_2d=True)
    wave = audio.mean(1)
    r = stats.row('valid',d,d['act'],path,s.snap(path,on)[f+1],f)
    z = [a.recent(wave,sr,f.clip(0)+h,r[2],P,O) for h in (0,2)]
    x = np.column_stack([r[1],z[0],z[1][:,[5,6,12,13,19,20,28,29,37,38,46,47]]])
    return 'valid',x,*r[2:]

if mode=='starttest':
    models,th = a.load_model('live')
    for item in valid:
        if 'op38' not in item['key'] and 'CaoJ03M' not in item['key']: continue
        d = load(item)
        for level in ([2,.05,.1,.15] if 'op38' in item['key'] else [2]):
            act = seed(d,level)
            path = s.tracker.track(act,d['on'],d['P'],d['O'])
            row = validrow(item['audio'],d,path)
            p = a.decide(row,s.predict([row],models)[0],th)
            e = abs(p-d['b'])
            print(item['key'],level,'MAE',e.mean(),'total',e.sum(),'first10',e[d['t']<10].sum(),'worst',s.profile(d['t'],e[:,None]))
            if 'op38' in item['key']:
                print('pred',p[:18].round(2),'path',path[d['f'][1:18]])
            else:
                print('time,truth,matched,pred,error')
                print(np.column_stack([d['t'],d['b'],d['on'][path[d['f']].clip(0)],p,e])[np.argsort(-e)[:16]].round(3))
                print('30s masses',np.bincount((d['t']//30).astype(int),weights=e).round(2))
    n = 0
    for key,d in s.pieces('A'):
        if not len(repeat_pitches(d['P'],d['O'])): continue
        d['act'] = s.C.asst_c.load_onset_activations('ext',key)[0]
        changed = seed(d) is not d['act']
        print('A repeated',key,changed)
        n += changed
    print('A triggered',n)

def start_predictions(d,source,level,model):
    models,th = model
    act = seed(d,level)
    path = s.tracker.track(act,d['on'],d['P'],d['O'])
    row = validrow(source,d,path)
    pred = a.decide(row,s.predict([row],models)[0],th)
    if act is d['act']:
        return pred,pred
    # In a repeated opening with a confirmed first match, anticipate the second
    # after 200ms if the tracker has never moved beyond the first score event.
    f = d['f']
    first, = np.where(path==0)
    if len(first):
        guard = (f>=first[0]+10)&(np.maximum.accumulate(path)[f.clip(0)]==0)
        return pred,np.where(guard,np.maximum(pred,d['on'][1]),pred)
    return pred,pred

if mode=='seedfit':
    model = a.load_model('live')
    examples = []
    for key,d in s.pieces('A'):
        if not len(repeat_pitches(d['P'],d['O'])): continue
        d['act'] = s.C.asst_c.load_onset_activations('ext',key)[0]
        if seed(d) is not d['act']:
            examples.append((key,d,a.paths[key]))
    item = next(r for r in valid if 'op38' in r['key'])
    examples.append((item['key'],load(item),item['audio']))
    scores = []
    for level in (2.,.05,.10,.15):
        errors = []
        for key,d,source in examples:
            pp = start_predictions(d,source,level,model)
            err = abs(np.column_stack(pp)-d['b'][:,None])
            worst = s.profile(d['t'],err)
            print(level,key,len(err),'sums',err.sum(0),'first10',err[d['t']<10].sum(0),'worst',worst)
            errors.append(err.sum(0))
        print('A totals, valid',np.sum(errors[:-1],axis=0),errors[-1])
        for option,e in enumerate(np.sum(errors,axis=0)):
            scores.append((float(e),option,level))
    _,guard,level = min(scores)
    print('frozen',guard,level)
    (a.work/'seed.json').write_text(json.dumps([guard,level]))

if mode=='seedtest':
    model = a.load_model('live')
    guard,level = json.loads((a.work/'seed.json').read_text())
    for g in ('B','odd'):
        rows = []
        count = 0
        for key,d in s.pieces(g):
            p = np.load(a.work/(key+'.live.pred.npy'))
            q = p
            if len(repeat_pitches(d['P'],d['O'])):
                d['act'] = s.C.asst_c.load_onset_activations('ext',key)[0]
                if seed(d,level) is not d['act']:
                    count += 1
                    q = start_predictions(d,a.paths[key],level,model)[guard]
                    print(key,'changed reports',sum(p!=q))
            cat,floor = s.causes(d)
            floor[d['f']<0] = abs(d['on'][0]-d['b'][d['f']<0])
            rows.append(stats.record(g,key,d,dict(v7=np.load(s.tmp/(key+'.k.npy')),live=p,seed=q),cat,floor))
            np.save(a.work/(key+'.seed.npy'),q)
        stats.save(rows,f'asst_b_v8_seed_{g}.csv')
        print(g,'triggered',count,'total',len(rows))
if mode=='seedci':
    import csv
    rows = []
    for g in ('B','odd'):
        with open(f'asst_b_v8_seed_{g}.csv') as fp:
            rows.extend(csv.DictReader(fp))
    stats.summary(rows,['v7','live','seed'])
