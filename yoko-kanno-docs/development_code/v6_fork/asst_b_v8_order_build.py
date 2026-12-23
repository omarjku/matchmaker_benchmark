"""Reproduce the separately tested ordinal alternative without mutating v8."""
from pathlib import Path
import shutil
import csv
import sys
import numpy as np
mode=sys.argv[-1]
here=Path(__file__).resolve().parent
src=here.parent/'v8_candidate/yoko-kanno-audio'
dst=here/'asst_b_v8_order/yoko-kanno-audio'
if mode=='orderbuild':
    dst.mkdir(parents=True,exist_ok=True)
    for p in src.iterdir():
        if p.is_file(): shutil.copyfile(p,dst/p.name)
    file=dst/'asst_b_v8_online.py'
    s=file.read_text().replace('    steps = -1','    probs = np.empty(len(bias))')
    s=s.replace('        steps += probability > .45','''        probs[h] = probability
    # Shrink inconsistent ordinal decisions towards their monotone envelopes.
    steps = -1
    for h in range(len(probs)):
        lower = np.min(probs[:h+1])
        upper = np.max(probs[h:])
        steps += .5*probs[h] + .25*(lower+upper) > .45''')
    file.write_text(s)
    print(dst)
if mode=='ordercheck':
    sys.path.insert(0,str(dst))
    from asst_b_v8_online import AudioReporter,HarmonicFlux
    import asst_b_v8_plateau as sweep
    import soundfile as sf
    a,s=sweep.a,sweep.s
    models,th=a.load_model('live')
    for i,(key,d) in enumerate(s.pieces('A')):
        if i%35 and '17-1__GuoE02M' not in key: continue
        path,on,O,P=[d[n] for n in ('k','on','O','P')]
        f=np.arange(len(path))
        act=s.C.asst_c.load_onset_activations('ext',key)[0]
        x,k=s.features(on,O,path,f,s.snap(path,on)[1:])
        audio,sr=sf.read(a.paths[key],dtype='f',always_2d=True)
        wave=audio.mean(1)
        hop=sr//50
        z=a.recent(wave,sr,f,k,P,O)
        extra=a.recent(wave,sr,f+2,k,P,O)[:,[5,6,12,13,19,20,28,29,37,38,46,47]]
        row=key,np.column_stack([x,s.evidence(act,f,k,O,P),z,extra]),k,None,on,None,f
        p=s.predict([row],models)[0]
        expected=dict(sweep.decisions(row,p,p,th,{'order':[.5]}))['order0.5']
        rep=AudioReporter(on,P,O)
        flux=HarmonicFlux(sr,hop)
        wave=np.pad(wave,(0,8*hop))
        out=[]
        for j in range(len(f)+7):
            v=flux.push(wave[j*hop:(j+1)*hop])
            if j>=7:
                rep.push(int(path[j-7]),act[j-7],v)
                out.append(rep.position())
        print(key,len(f),'mismatch',sum(expected!=out))
        assert np.array_equal(expected,out)
if mode=='orderci':
    import asst_b_audio3 as stats
    rows=[]
    for g in ('B','odd'):
        with open(f'asst_b_audio3_{g}.csv') as fp:
            baseline=list(csv.DictReader(fp))
        with open(f'asst_b_v8_plateau_{g}.csv') as fp:
            for r,t in zip(baseline,csv.DictReader(fp)):
                assert r['key']==t['key']
                for field in ('','_hits','_worst'):
                    r['order'+field]=t['order0.5'+field]
                for c in 'CXLAHMS':
                    r[c+'_order']=t[c+'_order0.5']
                rows.append(r)
    stats.summary(rows,['v7','order'])
