"""Use the most recent *delivered* audio hop in the same streaming interface."""
import sys
import pickle
import numpy as np
import soundfile as sf
mode = sys.argv[-1]
import asst_b_audio2 as a
import asst_b_audio3 as stats
s = a.s

def rows(g):
    for (key,x,k,y,on,b,f),(_,d) in zip(a.rows(g),s.pieces(g)):
        cache = a.work/(key+'.live.npy')
        if not cache.exists():
            audio,sr = sf.read(a.paths[key],dtype='float32',always_2d=True)
            z = a.recent(audio.mean(1),sr,f.clip(0)+2,k,d['P'],d['O'])
            np.save(cache,z)
        z = np.load(cache)
        # Keep the entire rise history, concatenating the two newest time slices.
        tail = z[:,[5,6,12,13,19,20,28,29,37,38,46,47]]
        yield key,np.column_stack([x,tail]),k,y,on,b,f

if mode=='livefit':
    data = list(rows('A'))
    print('A features ready',len(data))
    it,th = a.select(data)
    models = a.train(data,it)
    with (a.work/'live.pkl').open('wb') as fp:
        pickle.dump((models,th),fp)
    print('frozen',it,th)

if mode=='livetest':
    models,th = a.load_model('live')
    for g in ('B','odd'):
        records = []
        for r,(key,d) in zip(rows(g),s.pieces(g)):
            assert key==r[0]
            pred = a.decide(r,s.predict([r],models)[0],th)
            np.save(a.work/(key+'.live.pred.npy'),pred)
            cat,floor = s.causes(d)
            floor[d['f']<0] = abs(d['on'][0]-d['b'][d['f']<0])
            with np.load(a.work/(key+'.diag.npz')) as p:
                records.append(stats.record(g,key,d,dict(v7=p['v7'],causal=p['causal'],live=pred),cat,floor))
        stats.save(records,'asst_b_v8_live_'+g+'.csv')
        print('scored',g,len(records))

if mode=='liveci':
    import csv
    records = []
    for g in ('B','odd'):
        with open('asst_b_v8_live_'+g+'.csv') as fp:
            records.extend(csv.DictReader(fp))
    stats.summary(records,['v7','causal','live'])
    for r in records:
        for c in ['','C_','X_','L_','A_','H_','M_','S_']:
            r[c+'v7'] = r[c+'causal']
        for c in ['_worst','_hits']:
            r['v7'+c] = r['causal'+c]
    print('second block uses stamp-limited flux as reference (v7 column)')
    stats.summary(records,['v7','live'])
