"""Final targeted replay only, without invoking the benchmark or scoring untrusted rows."""
import json,sys
import numpy as np
mode=sys.argv[-1]
import asst_b_v8_opening as opening
import asst_b_v8_plateau as sweep
a,s=opening.a,opening.s
models,th=a.load_model('live')
guard,level=json.loads((a.work/'seed.json').read_text())
total=[]
for item in opening.valid:
    key=item['key']
    if not (key.startswith('vienna') or 'CaoJ03M' in key): continue
    if s.audit[key]['verdict'] not in ('TRUSTED','REVIEW'): continue
    d=opening.load(item)
    act=opening.seed(d,level)
    path=s.tracker.track(act,d['on'],d['P'],d['O'])
    r=opening.validrow(item['audio'],d,path)
    p=s.predict([r],models)[0]
    pred=dict(sweep.decisions(r,p,p,th,{'order':[.5]}))['order0.5']
    contrast=dict(sweep.post.variants(r,p,p,th,{'chord':[.15]}))['chord0.15']
    out=np.column_stack([contrast,pred])
    if guard and act is not d['act']:
        f=d['f']
        first,=np.where(path==0)
        if len(first):
            mask=(f>=first[0]+10)&(np.maximum.accumulate(path)[f.clip(0)]==0)
            out[mask]=np.maximum(out[mask],d['on'][1])
    err=abs(out-d['b'][:,None])
    print(key,len(err),'v8 and order MAE',err.mean(0),'sum',err.sum(0),'first10',err[d['t']<10].sum(0),'max window',s.profile(d['t'],err))
    total.append(err)
print('targeted only',len(total),np.vstack(total).mean(0))
