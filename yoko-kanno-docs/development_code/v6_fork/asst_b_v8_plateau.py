"""Fresh A-only decisions after the contrast rule. Each intervention changes one signal."""
import csv,json,sys
import numpy as np
mode=sys.argv[-1]
import asst_b_v8_post as post
s,a,stats=post.s,post.a,post.stats
grid=dict(order=[.5,1.],attack=[.03,.07],cardinality=[.05,.1],pulse=[.03,.06],
          rest=[.04,.08],repeat=[.04,.1],quiet=[.05,.1])
def decisions(r,p,q,cut,options):
    key,x,k,y,on,b,f=r
    z=x[:,-8:].reshape(len(x),4,2)
    raw=z.max(2)
    global_peak=x[:,-12:-10].max(1)
    scale=np.maximum(.01,global_peak[:,None])
    strength=raw/scale
    base=p.copy()
    base[:,1:4]+=.15*np.diff(strength,axis=1)
    order=.5*(np.minimum.accumulate(base,1)+np.maximum.accumulate(base[:,::-1],1)[:,::-1])
    age=x[:,0]
    # Compare arrival to a robust independent tempo from multiple trailing spans.
    tempo=np.median(x[:,[21,31,41,51,61]],axis=1)
    j=(k[:,None]+np.arange(4)).clip(0,len(on)-1)
    gap=np.diff(on[j],axis=1)
    arrive=(on[j[:,1:]]-on[k,None])/np.maximum(.1,tempo[:,None])
    pulse=np.clip((age[:,None]+.13-arrive)/np.maximum(.04,gap/np.maximum(.1,tempo[:,None])),-1,1)
    # Discount broad chords that can win a maximum by chance.
    card=x[:,[9,11,13,15]]
    adjusted=strength/np.sqrt(np.maximum(1,card))
    # Suppress near-identical adjacent chord evidence (repeated-note ambiguity).
    tied=(abs(np.diff(strength,axis=1))<.01)&(strength[:,:3]>.3)
    delta=dict(attack=np.diff((z[:,:,1]-z[:,:,0])/scale,axis=1),
               cardinality=np.diff(adjusted-strength,axis=1),
               pulse=pulse,rest=-((age[:,None]>.6)&(strength[:,1:]<.25)).astype(float),
               repeat=-tied.astype(float),quiet=-np.diff(strength,axis=1)*(global_peak[:,None]<.1))
    # Reference kept for the prior harness' parity assertion only.
    yield 'ref',a.decide(r,p,cut)
    for name,weights in options.items():
        for w in weights:
            val=base.copy()
            if name=='order': val=(1-w)*base+w*order
            else: val[:,1:4]+=w*delta[name]
            yield name+str(w),a.decide(r,val,cut)

def evaluate(g,opts):
    with open(f'asst_b_v8_post_{g}.csv') as fp:
        baseline=list(csv.DictReader(fp))
    out=[]
    for row,ref in zip(post.run(g,opts,decisions),baseline):
        assert row['key']==ref['key']
        for field in ('','_hits','_worst'):
            row['v7'+field]=float(ref['chord0.15'+field])
        for c in 'CXLAHMS':
            row[c+'_v7']=float(ref[c+'_chord0.15'])
        out.append(row)
    assert len(out)==len(baseline)
    stats.save(out,f'asst_b_v8_plateau_{g}.csv')
    return out

if mode=='plateaufit':
    rows=evaluate('A',grid)
    def score(name):
        return int(sum(r[name+'_worst']>1 for r in rows)),float(sum(r[name] for r in rows)/sum(r['n'] for r in rows))
    print('A v8 baseline',score('v7'))
    options={}
    for name,weights in grid.items():
        ranking=sorted((score(name+str(w)),w) for w in weights)
        print(name,ranking)
        options[name]=[ranking[0][1]]
    (a.work/'plateau.json').write_text(json.dumps(options))
    print('frozen',options)
if mode=='plateautest':
    opts=json.loads((a.work/'plateau.json').read_text())
    for g in ('B','odd'):
        print(g,len(evaluate(g,opts)))
if mode=='plateauci':
    opts=json.loads((a.work/'plateau.json').read_text())
    rows=[]
    for g in ('B','odd'):
        with open(f'asst_b_v8_plateau_{g}.csv') as fp:
            rows.extend(csv.DictReader(fp))
    print('v7 field is frozen v8')
    stats.summary(rows,['v7']+[k+str(v[0]) for k,v in opts.items()])
