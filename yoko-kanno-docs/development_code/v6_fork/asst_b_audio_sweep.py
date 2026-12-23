"""Track C. Run prepare, fit, proof, attack, test in order (one process at a time)."""
import json, os, resource, sys, time, pickle
from pathlib import Path
import numpy as np
from threading import Thread

def memguard():
    while True:
        if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss > 2_500_000_000:
            os._exit(88)
        time.sleep(1)
Thread(target=memguard, daemon=True).start()
H = Path(__file__).resolve().parent
team = H.parent / 'team'
V = H.parents[1] / 'code/matchmaker_benchmark/submissions/yoko-kanno-audio-v6'
sys.path[:0] = list(map(str,[V,team,H.parent]))
import si_online as tracker
from asst_c_online import Report2Online
mode = sys.argv.pop()
import asst_b3_eval as C
assert Path(tracker.__file__).parent == V
tmp = Path('<scratch>/cpa-audio')
tmp.mkdir(exist_ok=True)
audit = json.loads((team/'gt_audit_all.json').read_text())

def keys(g):
    return [k for k in C.folds(g in ('B','odd'))[g] if audit[k]['verdict'] in ('TRUSTED','REVIEW')]

def snap(path,on):
    rep = Report2Online(on,w_geom=.65,geom_tau=2.5)
    b = np.empty(len(path)+1)
    b[0] = on[0]
    for i,k in enumerate(path.tolist()):
        rep.push(k)
        b[i+1] = rep.position()
    return b

def prepare(g):
    for n,key in enumerate(keys(g)):
        file = tmp/(key+'.npz')
        if file.exists(): continue
        act,(on,P,O),c = C.load(g,key)
        order = np.lexsort((c['gt_b'],c['gt_t']))
        t,b = c['gt_t'][order], c['gt_b'][order]
        target = np.searchsorted((on[1:]+on[:-1])/2,b)
        frames = np.arange(len(act))/50
        j = np.searchsorted(t,frames,'right')-1
        pk = np.where(j<0,-1,target[j]).astype('i4')
        f = np.searchsorted(frames+.12,t,'right')-1
        k = tracker.track(act,on,P,O)
        a,r = [snap(path,on)[f+1] for path in (k,pk)]
        np.savez(file,t=t,b=b,on=on,f=f,k=k,pk=pk,a=a,r=r,O=O,P=P)
        if n%40==0: print(g,n,key,flush=True)

def pieces(g):
    for key in keys(g):
        with np.load(tmp/(key+'.npz')) as file:
            yield key,dict(file)

def diag(g):
    rows=[]
    for key,d in pieces(g):
        on,b,a,r = (d[x] for x in ('on','b','a','r'))
        off = abs(on[np.searchsorted((on[1:]+on[:-1])/2,b)]-b)>.0001
        rows.append((key,len(b),abs(a-b).sum(),abs(r-b).sum(),off.sum(),abs(a-b).max()))
    v=np.array([r[1:] for r in rows]).sum(0)
    print(g,len(rows),v[:4],v[1:3]/v[0])
    for key,n,a,r,m,x in sorted(rows,key=lambda z:-z[2])[:8]:
        print(key,n,round(a,2),round(r,2),m,round(x,2))

if mode=='prepare':
    prepare('A')
    diag('A')

# Each row represents a possible report time, with no access to the query label.
def features(on,O,path,frames,base):
    f = frames.clip(0)
    ev = np.flatnonzero((path>=0)&(np.diff(path,prepend=-1)!=0))
    j = np.searchsorted(ev,f,'right')-1
    ev = np.r_[0,ev]
    j += 1
    idx = np.r_[0,path[ev[1:]]]
    k = idx[j]
    age = (f-ev[j])*.02
    def ix(i):
        return np.clip(k+i,0,len(on)-1)
    def div(x,y):
        return x / np.maximum(y,.001)
    chord = np.diff(O)
    s = np.searchsorted(on,base)-k
    x = [age,s,j==0,on[k]%1,k==0,k==len(on)-1]
    for i in range(-1,5):
        x.extend((on[ix(i+1)]-on[ix(i)], chord[ix(i)]))
    for h in (1,2,3,4,8,16):
        prev = (j-h).clip(0)
        dt = (ev[j]-ev[prev])*.02
        db = on[k]-on[idx[prev]]
        speed = div(db,dt).clip(0,12)
        x.extend((dt,db,k-idx[prev],speed))
        for i in (1,2,3):
            expect = div(on[ix(i)]-on[k],speed)
            x.extend((expect-age,div(age+.13,expect)))
    for h in (2,3,4):
        prev = (j-h).clip(0)
        nxt = (j-h+1).clip(0)
        x.extend(((ev[nxt]-ev[prev])*.02,on[idx[nxt]]-on[idx[prev]]))
    return np.array(x,dtype='f4').T.copy(),k

def matrix(g,kind):
    rows=[]
    for key,d in pieces(g):
        on = d['on']
        x,k = features(on,d['O'],d[kind],d['f'],d['r' if kind=='pk' else 'a'])
        if kind=='k':
            act=C.asst_c.load_onset_activations('ext',key)[0]
            x=np.column_stack([x,evidence(act,d['f'],k,d['O'],d['P'])])
        target = np.searchsorted((on[1:]+on[:-1])/2,d['b'])-k
        rows.append((key,x,k,target,on,d['b'],d['f']))
    return rows

def train(rows):
    from sklearn.ensemble import HistGradientBoostingClassifier
    x = np.concatenate([r[1] for r in rows])
    y = np.concatenate([r[3] for r in rows])
    models=[]
    for h in range(4):
        model=HistGradientBoostingClassifier(max_iter=90,max_leaf_nodes=15,min_samples_leaf=55,
                    learning_rate=.10,l2_regularization=2,early_stopping=False,random_state=42)
        model.fit(x,y>h)
        models.append(model)
    return models

def predict(rows,models):
    x=np.concatenate([r[1] for r in rows])
    prob=np.stack([m.predict_proba(x)[:,1] for m in models],1)
    return np.split(prob,np.cumsum([len(r[1]) for r in rows[:-1]]))

def decision(row,prob,threshold=.5):
    key,x,k,y,on,b,f=row
    step = (prob>threshold).sum(1)
    step = np.where(step==4,np.maximum(step,x[:,1].astype(int)),step)
    return on[np.where(f<0,0,(k+step).clip(0,len(on)-1))]

def fit(kind):
    rows=matrix('A',kind)
    # Hold out compositions within A.
    comps=sorted(set(r[0].rsplit('__',1)[0] for r in rows))[::4]
    dev=[r for r in rows if r[0].rsplit('__',1)[0] in comps]
    sub=[r for r in rows if r[0].rsplit('__',1)[0] not in comps]
    probs=predict(dev,train(sub))
    print('A check',len(dev),'base',np.concatenate([abs(on[(k+x[:,1].astype(int)).clip(0,len(on)-1)]-b) for _,x,k,y,on,b,f in dev]).mean())
    scores=[]
    for th in (.4,.45,.5,.55,.6):
        err=np.concatenate([abs(decision(r,p,th)-r[5]) for r,p in zip(dev,probs)])
        print(th,err.mean(),(err<=.1).mean())
        scores.append((err.mean(),th))
    th=min(scores)[1]
    with (tmp/(kind+'.pkl')).open('wb') as fp:
        pickle.dump((train(rows),th),fp)
    print('frozen',kind,th)

if mode=='fit': fit('pk')

def profile(t,e):
    left=np.flatnonzero(np.r_[True,t[1:]!=t[:-1]])
    right=np.searchsorted(t,t[left]+30,'right')
    end=np.searchsorted(right,len(t))+1
    return np.array([np.median(e[i:j],axis=0) for i,j in zip(left[:end],right[:end])]).max(0)

def apply(g,kind):
    rows=matrix(g,kind)
    with (tmp/(kind+'.pkl')).open('rb') as fp:
        models,th=pickle.load(fp)
    start=time.monotonic()
    probs=predict(rows,models)
    print(g,'predict seconds',time.monotonic()-start)
    for row,p in zip(rows,probs):
        out=decision(row,p,th)
        np.save(tmp/(row[0]+'.'+kind+'.npy'),out)

def results(g,test=False):
    for key,d in pieces(g):
        pred=[d['a'],d['r'],np.load(tmp/(key+'.pk.npy'))]
        if test: pred.append(np.load(tmp/(key+'.k.npy')))
        e=abs(np.stack(pred,1)-d['b'][:,None])
        yield key,d,e,profile(d['t'],e)

def summary(g,test=False):
    data=list(results(g,test))
    print(g,len(data))
    n=np.array([len(e) for _,_,e,_ in data])
    print(n.sum(),'notes')
    w=np.array([w for *_,w in data])
    sums=np.array([e.sum(0) for _,_,e,_ in data])
    hit=np.array([(e<=.1).sum(0) for _,_,e,_ in data])
    rng=np.random.default_rng(42)
    reps=rng.multinomial(len(n),np.full(len(n),1/len(n)),size=10000)
    reps=np.vstack([np.ones(len(n)),reps])
    mae=(reps@sums)/(reps@n)[:,None]
    acc=(reps@hit)/(reps@n)[:,None]
    tr=(reps@(w<=1))/len(n)
    def ci(a):
        return '%.6f [%.6f, %.6f]'%(a[0],*np.quantile(a[1:],[.025,.975]))
    for i in range(sums.shape[1]):
        print(i,ci(mae[:,i]),ci(acc[:,i]),ci(tr[:,i]),w[:,i].max())
    for i,j in [(0,1),(1,2),(0,2)]+([(0,3),(3,2)] if test else []):
        print(i,j,ci(mae[:,i]-mae[:,j]),ci(acc[:,j]-acc[:,i]))
    for i in np.argsort(-sums[:,0])[:8]:
        print(data[i][0],n[i],np.round(sums[i],1),w[i])
    for key,_,e,m in data:
        if np.any(m>1): print('lost',key,m)

if mode=='proof':
    for g in ('B','odd'):
        prepare(g)
        diag(g)
        apply(g,'pk')
        summary(g)

def evidence(act,f,k,O,P):
    # Max onset strength for current and adjacent score chords in trailing bins.
    out=[]
    for lo,hi in ((0,1),(1,3),(3,7)):
        block=np.maximum.reduce([act[(f-i).clip(0)] for i in range(lo,hi)])
        out.extend([block.max(1),block.sum(1)])
        for h in (-1,0,1,2):
            pos=(k+h).clip(0,len(O)-2)
            v=np.zeros(len(f),dtype='f4')
            for j in range((O[pos+1]-O[pos]).max()):
                ii=np.flatnonzero(O[pos]+j<O[pos+1])
                v[ii]=np.maximum(v[ii],block[ii,P[O[pos[ii]]+j]])
            out.append(v)
    return np.column_stack(out)

if mode=='attack': fit('k')
if mode=='test':
    for g in ('B','odd'):
        apply(g,'k')
        summary(g,True)

if mode=='export':
    from asst_b_audio_online import AudioReporter
    with (tmp/'k.pkl').open('rb') as fp:
        models,th=pickle.load(fp)
    assert th==.5
    trees=np.zeros((4,90,29,5))
    for h,m in enumerate(models):
        for i,(tree,) in enumerate(m._predictors):
            nodes=tree.nodes
            trees[h,i,:len(nodes)]=np.stack([nodes[s] for s in ('feature_idx','num_threshold','left','right','value')],1)
    np.savez_compressed(H/'asst_b_audio_online.npz',trees=trees,bias=[m._baseline_prediction.item() for m in models])
    for key,d in list(pieces('A'))[::35]:
        act=C.asst_c.load_onset_activations('ext',key)[0]
        on,O,P,path = [d[x] for x in ('on','O','P','k')]
        f=np.arange(len(path))
        x,k=features(on,O,path,f,snap(path,on)[1:])
        x=np.column_stack([x,evidence(act,f,k,O,P)])
        row=(key,x,k,None,on,None,f)
        expected=decision(row,predict([row],models)[0])
        rep=AudioReporter(on,P,O)
        start=time.monotonic()
        out=[]
        for i,v in zip(path.tolist(),act):
            rep.push(i,v)
            out.append(rep.position())
        print(key,len(path),sum(expected!=out),'RTF',(time.monotonic()-start)*50/len(path))
        assert np.array_equal(expected,out)

def causes(d):
    t,b,f,k,pk,on = [d[x] for x in ('t','b','f','k','pk','on')]
    obs = np.where(f<0,-1,k[f.clip(0)])
    oracle = np.where(f<0,-1,pk[f.clip(0)])
    target = np.searchsorted((on[1:]+on[:-1])/2,b)
    # Strict local inversion relative to *both* nearest neighbours.
    low = np.minimum(np.roll(b,1),np.roll(b,-1))
    high = np.maximum(np.roll(b,1),np.roll(b,-1))
    reversal = (b<low-.1)|(b>high+.1)
    reversal[[0,-1]]=False
    _,start,count=np.unique(f,return_index=True,return_counts=True)
    conflict=np.repeat(np.maximum.reduceat(b,start)-np.minimum.reduceat(b,start)>.1,count)
    med=b[np.lexsort((b,f))][start+count//2]
    floor=abs(b-np.repeat(med,count))
    categories=np.select([conflict,reversal,obs<oracle,obs>oracle,target<=oracle,target>oracle+1],
                         np.arange(6),default=6)
    return categories,floor

if mode=='diagnose':
    with (tmp/'table.md').open('w') as fp:
        for g in ('B','odd'):
            print('### '+g+'\n',file=fp)
            print('| Recording | Audit | N | v6 | GT/v6 | GT/fit | Audio/fit | Worst 30 s v6/fit | Peak v6/fit | ≥1 v6/fit | Main v6/fit | Peak v6 time and class |',file=fp)
            print('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|',file=fp)
            mass=np.zeros((7,2))
            floor=0
            counts=[]
            for key,d,e,w in sorted(results(g,True),key=lambda r:-r[2][:,0].sum()):
                cat,lb=causes(d)
                floor+=lb.sum()
                err=e[:,[0,3]]
                by=np.stack([np.bincount(cat,weights=v,minlength=7) for v in err.T],1)
                mass+=by
                counts.append([len(e),*err.sum(0),*(err>=1).sum(0),lb.sum()])
                def pair(x):
                    return '/'.join(map(str,x))
                codes='CXLAHMS'
                main=pair([codes[i] if v else '–' for i,v in zip(by.argmax(0),err.sum(0))])
                i=err[:,0].argmax()
                peak=('%.2f s %s'%(d['t'][i],codes[cat[i]])) if err[i,0] else '–'
                print('| `'+key+'` |',audit[key]['verdict'],'|',len(e),'|',' | '.join('%.5f'%v for v in e.mean(0)),'|',pair(w[[0,3]].round(3)),'|',pair(err.max(0).round(2)),'|',pair((err>=1).sum(0)),'|',main,'|',peak,'|',file=fp)
            print(file=fp)
            c=np.array(counts)
            print(g,c.sum(0),floor/c[:,0].sum(),'better equal worse',sum(c[:,1]>c[:,2]),sum(c[:,1]==c[:,2]),sum(c[:,1]<c[:,2]))
            print('masses and gains',np.c_[mass,mass[:,0]-mass[:,1]].round(2))

if mode=='sensitivity':
    import csv
    composition={}
    for folder in ('chopin_cleaned','jiang2023','kraisler','benetos2012'):
        with (C.EXT/folder/'pairs.csv').open() as fp:
            for row in csv.DictReader(fp):
                pid=row['id'] if folder=='chopin_cleaned' else folder+'/'+row['id']
                composition[pid.replace('/','__')]=row['piece'].removesuffix('_no_repeat').removesuffix('_repeat')
    for g in ('B','odd'):
        values=[]
        groups={}
        for key,d in pieces(g):
            cat,lb=causes(d)
            err=abs(d['a']-d['b'])-abs(np.load(tmp/(key+'.k.npy'))-d['b'])
            mask=cat>=2
            values.append([len(err),err.sum(),mask.sum(),err[mask].sum(),(d['t']<0).sum(),(d['f']<0).sum()])
            group=key.rsplit('__',1)[0] if g=='B' else composition[key]
            groups[group]=groups.get(group,np.zeros(2))+values[-1][:2]
        v=np.array(values)
        print(g,v.sum(0),'max regressions',np.sort(v[:,1])[:3])
        for a in [v[:,2:4],np.array(list(groups.values()))]:
            weights=np.random.default_rng(42).multinomial(len(a),np.full(len(a),1/len(a)),size=10000)
            res=weights@a
            print(len(a),a[:,1].sum()/a[:,0].sum(),np.quantile(res[:,1]/res[:,0],[.025,.975]))
