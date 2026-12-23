"""Re-use saved results without rerunning held-out models."""
import csv
import numpy as np
import sys
mode=sys.argv[-1]
import asst_b_audio3 as stats
rows = []
for g in ('A','B','odd'):
    with open(f'asst_b_v8_post_{g}.csv') as fp:
        post=list(csv.DictReader(fp))
    n=sum(int(r['n']) for r in post)
    for k in ['v7','chord0.15']:
        errors=sum(float(r[k]) for r in post)
        worst=max(float(r[k+'_worst']) for r in post)
        print(g,k,'pieces',len(post),'notes',n,'mae',errors/n,'worst',worst,'hits',sum(float(r[k+'_hits']) for r in post)/n)
    if g=='A': continue
    with open(f'asst_b_audio3_{g}.csv') as fp:
        base=list(csv.DictReader(fp))
    for r,p in zip(base,post):
        assert r['key']==p['key'] and r['n']==p['n']
        for field in ('','_hits','_worst'):
            r['v8'+field]=p['chord0.15'+field]
        for c in 'CXLAHMS':
            r[c+'_v8']=p[c+'_chord0.15']
        rows.append(r)
stats.summary(rows,['v7','v8','causal','GTv7'])
