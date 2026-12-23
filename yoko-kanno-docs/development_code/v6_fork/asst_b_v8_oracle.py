"""One GT-tracker intervention with the frozen final v8 decision."""
import csv
import sys
import numpy as np
mode=sys.argv[-1]
import asst_b_v8_post as post
s,a,stats=post.s,post.a,post.stats
if mode=='gtfinal':
    models,th=a.load_model('live')
    for g in ('B','odd'):
        with open(f'asst_b_v8_post_{g}.csv') as fp:
            baseline=list(csv.DictReader(fp))
        rows=[]
        for (key,d),ref in zip(s.pieces(g),baseline):
            assert key==ref['key']
            d['act']=s.C.asst_c.load_onset_activations('ext',key)[0]
            r=post.validrow(a.paths[key],d,d['pk'])
            p=s.predict([r],models)[0]
            q=dict(post.variants(r,p,p,th,{'chord':[.15]}))['chord0.15']
            cat,floor=s.causes(d)
            floor[d['f']<0]=abs(d['on'][0]-d['b'][d['f']<0])
            row=stats.record(g,key,d,dict(gt=q),cat,floor)
            for field in ('','_hits','_worst'):
                row['v7'+field]=float(ref['chord0.15'+field])
            for c in 'CXLAHMS':
                row[c+'_v7']=float(ref[c+'_chord0.15'])
            rows.append(row)
        assert len(rows)==len(baseline)
        stats.save(rows,f'asst_b_v8_gt_{g}.csv')
        print(g,len(rows))
if mode=='gtci':
    rows=[]
    for g in ('B','odd'):
        with open(f'asst_b_v8_gt_{g}.csv') as fp:
            rows.extend(csv.DictReader(fp))
    print('v7 column refers to v8')
    stats.summary(rows,['v7','gt'])
