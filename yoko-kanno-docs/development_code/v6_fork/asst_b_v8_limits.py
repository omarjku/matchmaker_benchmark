"""Saved path floors and valid-only Vienna diagnostics."""
import sys
import json
import numpy as np
import soundfile as sf
mode = sys.argv[-1]
import asst_b_audio2 as a
import asst_b_audio3 as stats
import asst_a_floors as floors
s = a.s

if mode=='floors':
    for g in ('B','odd'):
        values = []
        for key,d in s.pieces(g):
            b,f = d['b'],d['f']
            with np.load(a.work/(key+'.diag.npz')) as p:
                values.append([len(b),floors.grid_floor(f,b),floors.monotone_floor(f,b),
                               abs(p['v7']-b).sum(),abs(p['causal']-b).sum(),
                               (np.diff(p['v7'])<0).sum(),(np.diff(p['causal'])<0).sum()])
        v = np.sum(values,0)
        print(g,'n grid mono v7 flux nback7 nbackFlux',v,'rates',v[1:5]/v[0])

if mode=='vienna':
    import pickle
    with (s.tmp/'k.pkl').open('rb') as fp:
        v7,th = pickle.load(fp)
    causal,live = [a.load_model(k) for k in ('causal','live')]
    rows = []
    for r in json.loads((s.H.parent/'amt/valid_audio.json').read_text()):
        key = r['key']
        if not key.startswith('vienna'): continue
        assert key not in stats.quarantine
        print('audit',s.audit.get(key,{}).get('verdict','official valid'))
        if key in s.audit and s.audit[key]['verdict'] not in ('TRUSTED','REVIEW'): continue
        act,(on,P,O),ref = s.C.load('valid',key)
        t,b = ref['gt_t'],ref['gt_b']
        order = np.lexsort((b,t))
        t,b = t[order],b[order]
        f = np.searchsorted(np.arange(len(act))/50+.12,t,'right')-1
        path = s.tracker.track(act,on,P,O)
        base = s.snap(path,on)[f+1]
        d = dict(b=b,on=on,P=P,O=O)
        row = stats.row(key,d,act,path,base,f)
        fit = s.decision(row,s.predict([row],v7)[0],th)
        audio,sr = sf.read(r['audio'],dtype='f',always_2d=True)
        z = [a.recent(audio.mean(1),sr,f.clip(0)+h,row[2],P,O) for h in (0,2)]
        x = np.column_stack([row[1],z[0]])
        out = [base,fit]
        for (m,cut),xx in zip([causal,live],[x,np.column_stack([x,z[1][:,[5,6,12,13,19,20,28,29,37,38,46,47]]])]):
            test = key,xx,*row[2:]
            out.append(a.decide(test,s.predict([test],m)[0],cut))
        err = abs(np.column_stack(out)-b[:,None])
        print(key,sr,len(b),'v6 v7 flux live',err.mean(0),'worst',s.profile(t,err),'grid',floors.grid_floor(f,b)/len(b))
        print('worst onsets t b v6 v7 flux live')
        print(np.column_stack([t,b,*out])[np.argsort(-err[:,1])[:6]].round(3))
        rows.append(err)
    if rows: print('pooled',np.vstack(rows).mean(0))
