"""Diagnose all dev A lost windows and check compact contrast rule."""
import sys
import csv
import numpy as np
mode=sys.argv[-1]
import asst_b_v8_post as post
s,a=post.s,post.a
with open('asst_b_v8_post_A.csv') as fp:
    lost = [r['key'] for r in csv.DictReader(fp) if float(r['v7_worst'])>1]
m,th=a.load_model('live')
for key in lost:
    with np.load(s.tmp/(key+'.npz')) as file: d=dict(file)
    act=s.C.asst_c.load_onset_activations('ext',key)[0]
    row=post.stats.row(key,d,act,d['k'],d['a'],d['f'])
    t,b,f,on=d['t'],d['b'],d['f'],d['on']
    x=np.column_stack([row[1],np.load(a.work/(key+'.npy')),np.load(a.work/(key+'.live.npy'))[:,[5,6,12,13,19,20,28,29,37,38,46,47]]])
    r=key,x,*row[2:]
    p=s.predict([r],m)[0]
    pred=dict(post.variants(r,p,p,th,{'chord':[.15]}))
    e=abs(np.column_stack(list(pred.values()))-b[:,None])
    ends=np.searchsorted(t,t+30,'right')
    med=np.array([np.median(e[i:j],axis=0) for i,j in enumerate(ends[:np.searchsorted(ends,len(t))+1])])
    print(key,'worst',med.max(axis=0),'lost indices',np.flatnonzero(med[:,0]>1))
    i=med[:,0].argmax()
    sl=slice(max(0,i-2),ends[i]+2)
    print('window',t[i],t[ends[i]-1],ends[i]-i,'end of piece',t[-1])
    print('t gt tracker v6 v8 contrast normalized-pitch-max next3')
    z=x[:,-8:].reshape(len(x),4,2).max(2)/np.maximum(.01,x[:,-12:-10].max(1)[:,None])
    print(np.column_stack([t,b,on[d['k'][f].clip(0)],d['a'],*pred.values(),z])[sl].round(3))
