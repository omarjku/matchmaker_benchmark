"""Prefix checks, using eligible valid audio and the actual submission code."""
import os
import resource
import sys
import time
import json
from pathlib import Path
import numpy as np
import soundfile as sf
root = Path(__file__).resolve().parents[1]
folder = root/'v8_candidate/yoko-kanno-audio'
sys.path.insert(0,str(folder))
import solution as sol
assert Path(sol.__file__).parent==folder
assert os.getpriority(os.PRIO_PROCESS,0)>=10
audit = json.loads((root/'team/gt_audit_all.json').read_text())
valid = json.loads((root/'amt/valid_audio.json').read_text())
class Part:
    def __init__(self,key):
        with np.load(root/f'cache/score/{key}.npz') as d:
            self.data = {'onset_beat':d['onset'],'pitch':d['pitch']}
    def note_array(self):
        return self.data

legacy = Path('<scratch>/cpa-audio/followup/prebuffer.py').read_text()
scope = dict(__file__=str(folder/'solution.py'))
exec(compile(legacy[:legacy.index('register_method(')],'prebuffer.py','exec'),scope)
def stream(audio,part,legacy=False):
    proc = scope['PianoOnsetProcessor']() if legacy else sol.PianoOnsetProcessor()
    on = np.unique(part.data['onset_beat'])
    follower = sol.ScoreInformedFollower(on,part)
    out = []
    for i,hop in enumerate(audio):
        features,t = proc((hop,max(i-1,0)/50))
        if i:
            follower.step(features)
            out.append((t,follower.k,follower.get_current_position(),float(follower.seeded)))
    return np.array(out)

for r in valid:
    key = r['key']
    if not any(k in key for k in ('op38','CaoJ03M','D783')): continue
    assert audit[key]['verdict'] in ('TRUSTED','REVIEW')
    assert key not in json.loads((root/'team/gt_quarantine.json').read_text())['keys']
    wave,sr = sf.read(r['audio'],dtype='f',always_2d=True,frames=sol.HOP*650)
    if sr!=44100:
        from scipy.signal import resample_poly
        wave = resample_poly(wave,44100,sr,axis=0)
        wave = wave[:len(wave)//sol.HOP*sol.HOP]
    print('source rate',sr)
    part = Part(key)
    hops = wave.mean(1).reshape(-1,sol.HOP)
    start = time.monotonic()
    out = stream(hops,part)
    print(key,'RTF',(time.monotonic()-start)*50/len(hops),'peak RSS',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    assert np.array_equal(out,stream(hops,part,True))
    print('bounded and original output identical',len(out))
    for length in (105,319):
        short = stream(hops[:length],part)
        assert np.array_equal(short,out[:len(short)])
        print(length,'bit-exact')
    with np.load(root/f'cache/valid/{key}.npz') as d:
        t = d['gt_t']+json.loads((root/'team/label_offsets.json').read_text()).get(key,0)
        b = d['gt_b']
        keep = t<10
        idx = np.searchsorted(out[:,0],t[keep],'right')-1
        e = abs(out[idx.clip(0),2]-b[keep])
        print('first 10s count / mass',len(e),e.sum(),'seeded frames',out[:,3].sum())
        if 'op38' in key: print('t gt pred',np.column_stack([t[keep],b[keep],out[idx,2]]).round(3))
