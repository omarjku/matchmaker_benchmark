"""One fixed audio pass. 'check' uses unsealed data only for model execution.
'run' creates an exclusive output. 'summary' reads that CSV without model execution.
"""
import csv
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
R = HERE.parents[1]
SEA = R/'experiments/sealed2'
BENCH = R/'code/matchmaker_benchmark'
V6 = BENCH/'submissions/yoko-kanno-audio-v6'
V7 = R/'experiments/frozen/v7_submission'
V8 = R/'experiments/frozen/v8_submission'
OUT = HERE/'asst_b_sealed2_audio.csv'
KEYS = ['v6','v7','stamp','v8']
MODE = sys.argv[-1]

def sha(path):
    with path.open('rb') as fp:
        return hashlib.file_digest(fp,'sha256').hexdigest()

def verify():
    for folder in (V7,V8):
        files = folder.with_suffix('.sha256').read_text().splitlines()
        for line in files:
            digest, name = line.split()
            assert sha(folder/name)==digest, name
        assert {f.name for f in folder.iterdir() if f.is_file()}=={s.split()[1] for s in files}
        print(folder.name,'SHA256',len(files),'OK')
    for f in sorted(V6.iterdir()):
        if not f.is_file(): continue
        counterpart = (HERE/'submission' if f.name=='solution.py' else V7)/f.name
        assert sha(f)==sha(counterpart)
        print('v6 SHA256',sha(f),f.name,'OK')
    assert sha(V6/'solution.py')=='b5ab6d8fc9b7ba07283847e26ff01e94d01391aff48c565b71f434e9fec962af'
    for suffix,digest in [('py','bf10d80f1b29883ea3d80dc97ac175b0c0d572ba227315fe3dada253933d2e45'),
                          ('npz','970135d4b2b908ae9677a58ed7773cdc8bf82b734ca7defa220f1f8077437bb3')]:
        assert sha(HERE/('asst_b_audio3_online.'+suffix))==digest
        print('stamp SHA256',digest,suffix,'OK')

def inventory():
    manifest = json.loads((SEA/'manifest.json').read_text())
    rows = [r for r in manifest['recordings'] if not r['quarantined']]
    assert len(rows)==len(set(manifest['usable_keys']))==108
    assert {r['key'] for r in rows}==set(manifest['usable_keys'])
    assert not set(manifest['quarantine_keys']).intersection(manifest['usable_keys'])
    assert len(manifest['quarantine_keys'])==3
    assert not set(json.loads((HERE.parent/'team/label_offsets.json').read_text())).intersection(manifest['usable_keys'])
    sums = {t[1]:t[0] for t in (line.split() for line in (SEA/'SHA256SUMS.txt').read_text().splitlines())}
    assert sha(SEA/'manifest.json')==sums['manifest.json']
    for r in rows:
        assert r['gt_audit']['verdict'] in ('TRUSTED','REVIEW') and not r['gt_audit']['quarantined']
        assert r['canonical_comp'] and r['dataset'] in ('bpsd','musicnet')
        assert (R/'external_data'/r['audio_rel']).is_file()
        assert set(r['files'])=={'act','score','meter','gt'}
        for name in r['files'].values():
            assert sha(SEA/name)==sums[name],name
    print('manifest',sums['manifest.json'],'and',len(rows)*4,'eligible cache digests OK')
    for group in ('bpsd','musicnet','pooled'):
        sub = [r for r in rows if group in ('pooled',r['dataset'])]
        print(group,len(sub),'recordings',len({r['canonical_comp'] for r in sub}),'groups',
              sum(r['gt_quality']['n_gt_primary'] for r in sub),'primary annotations per manifest')
    return rows

class Part:
    def __init__(self,onset,pitch):
        self.data = {'onset_beat':onset,'pitch':pitch}
    def note_array(self):
        return self.data

def read_audio(path):
    y,sr=librosa.load(str(path),sr=None)
    if sr!=44100:
        y=librosa.resample(y=y,orig_sr=sr,target_sr=44100)
    return y

def load(r):
    paths={k:SEA/v for k,v in r['files'].items()}
    with np.load(paths['act']) as a:
        assert a['onset'].dtype==np.float16
        act=a['onset'].astype(np.float32)
    assert act.shape==(r['n_frames'],88) and np.isfinite(act).all()
    with np.load(paths['score']) as d:
        part=Part(d['onset'],d['pitch'])
    with np.load(paths['gt']) as d:
        gt=np.column_stack([d['gt_t'],d['gt_b']])
    assert len(gt)==r['gt_quality']['n_gt_primary'] and np.isfinite(gt).all() and gt[:,0].min()>=0
    meter=json.loads(paths['meter'].read_text())
    tracking.musical_beat_factors(gt[:,1],meter)
    return act,part,gt,meter

def delivered(wave):
    # Same streaming warmup as asst_b_v8_build.check.
    flux=sol.HarmonicFlux(44100,882)
    for i in range(0,len(wave)-881,882):
        v=flux.push(wave[i:i+882])
        if i>=7*882: yield v

def replay(act,part,wave,times):
    # Reuse the v6 tracker, identical across submissions, and existing batched
    # replay inputs. Query only required frame cells. No labels enter a reporter.
    on,P,O=sol.score_events(part)
    path=s.tracker.track(act,on,P,O)
    base=s.snap(path,on)
    clock=np.r_[0.,np.arange(len(act))/50+.12]
    cell=np.searchsorted(clock,times,'right')-1
    assert cell.min()>=0 and times.max()<=clock[-1]
    ids=np.unique(np.r_[0,cell])
    f=ids[1:]-1
    assert (f[-1]+8)*882<=len(wave)
    x,k=s.features(on,O,path,f,base[ids[1:]])
    x=np.column_stack([x,s.evidence(act,f,k,O,P)])
    z=a.recent(wave,44100,f,k,P,O)
    z2=a.recent(wave,44100,f+2,k,P,O)[:,[5,6,12,13,19,20,28,29,37,38,46,47]]
    def evaluate(mod,features):
        # The frozen advance kernels include the thresholds and contrast.
        rep=mod.AudioReporter(on,P,O)
        steps=np.fromiter((mod.advance(v,rep.bias,rep.trees) for v in features),dtype=int,count=len(f))
        return np.r_[on[0],on[(k+steps).clip(0,len(on)-1)]]
    preds=dict(v6=base[ids],v7=evaluate(v7,x),stamp=evaluate(stamp,np.column_stack([x,z])))
    follower=sol.ScoreInformedFollower(on,part)
    if follower.repeated_start:
        # Keep the actual v8 clipped-attack handling, including its initial projection.
        trace=[on[0]]
        for j,flux in zip(range(f[-1]+1),delivered(wave)):
            follower.step((act[j],flux))
            trace.append(follower.get_current_position())
        preds['v8']=np.array(trace)[ids]
    else:
        preds['v8']=evaluate(v8,np.column_stack([x,z,z2]))
    wp=np.column_stack([clock[ids]]+[preds[n] for n in KEYS])
    assert np.isfinite(wp).all() and np.all(np.diff(wp[:,0])>0)
    assert np.array_equal(ids[np.searchsorted(wp[:,0],times,'right')-1],cell)
    return wp

def metrics(wp,gt,meter):
    t,b=gt.T
    idx=np.searchsorted(wp[:,0],t,'right')-1
    assert idx.min()>=0
    factors=tracking.musical_beat_factors(b,meter)
    out={'n':len(gt)}
    for j,key in enumerate(KEYS,1):
        err=np.abs(wp[idx,j]-b)
        tr=tracking.check_tracking(wp[:,[0,j]],gt,segment_duration=30.,threshold=1.,beat_factors=factors)
        out.update({key+'_tracked':int(tr['tracked']), key+'_worst30':tr['worst_window']['deviation'],
                    key+'_failed_windows':tr['n_failed'],key+'_mass':err.sum(),key+'_mae':err.mean(),
                    key+'_hits':int((err<=.1).sum()),key+'_acc':(err<=.1).mean()})
    return out

def check():
    # Entire queried prefix at every frame, with duplicate annotations and warmup.
    for key in ('asap__Ballades_3__Ko11M','vienna__Chopin_op38__Chopin_op38_p20'):
        if key.startswith('asap'):
            act,(on,P,O),_=s.C.load('A',key)
            part=Part(np.repeat(on,np.diff(O)),P+21)
            source=a.paths[key]
        else:
            with np.load(a.work/(key+'.valid.npz')) as d:
                act=d['act']
                part=Part(np.repeat(d['on'],np.diff(d['O'])),d['P']+21)
            source=next(r['audio'] for r in json.loads((HERE.parent/'amt/valid_audio.json').read_text()) if r['key']==key)
        wave=read_audio(source)[:882*1008]
        act=act[:1000].astype('f2').astype('f')
        times=np.r_[0.,.04,.04,np.arange(len(act))/50+.12]
        wp=replay(act,part,wave,times)
        on,P,O=sol.score_events(part)
        six=s.Report2Online(on,w_geom=.65,geom_tau=2.5)
        seven=v7.AudioReporter(on,P,O)
        old=stamp.AudioReporter(on,P,O)
        eight=sol.ScoreInformedFollower(on,part)
        path=s.tracker.track(act,on,P,O)
        stream=[]
        for i,flux in enumerate(delivered(wave[:(len(act)+7)*882])):
            six.push(int(path[i]))
            seven.push(int(path[i]),act[i])
            old.push(int(path[i]),act[i],flux[:7])
            eight.step((act[i],flux))
            stream.append([six.position(),seven.position(),old.position(),eight.get_current_position()])
        assert np.array_equal(wp[1:,1:],stream)
        print('unsealed parity',key,len(stream),'frames x 4, bit exact, repeated opening',eight.repeated_start)
    meter={'position_unit':'denominator_note','changes':[{'start_score_beat':0,'denominator_notes_per_beat':3}]}
    row=metrics(np.array([[0,0,1.5,3,3.5],[1,0,1.5,3,3.5]]),np.array([[0,0],[1,0]]),meter)
    assert [row[k+'_tracked'] for k in KEYS]==[1,1,1,0] and row['v7_mae']==1.5
    print('compound meter and threshold boundary OK')
    for r in inventory():
        act,part,gt,meter=load(r)
        assert np.isfinite(part.data['onset_beat']).all()
        assert len(np.unique(part.data['onset_beat']))>=1
        info=a.sf.info(R/'external_data'/r['audio_rel'])
        assert info.samplerate==r['orig_sr']
        assert gt[:,0].max()+.05 < info.duration
    print('all eligible cache schemas and raw audio headers OK')

def run():
    rows=inventory()
    outputs=HERE/'asst_b_sealed2_paths'
    outputs.mkdir(exist_ok=False)
    start=time.monotonic()
    with OUT.open('x',newline='') as fp:
        for i,r in enumerate(rows,1):
            act,part,gt,meter=load(r)
            wave=read_audio(R/'external_data'/r['audio_rel'])
            wp=replay(act,part,wave,gt[:,0])
            del wave
            np.savez_compressed(outputs/(r['key']+'.npz'),wp=wp,gt=gt)
            entry={k:r[k] for k in ('dataset','key','canonical_comp','gt_type')}
            entry['audit']=r['gt_audit']['verdict']
            entry.update(metrics(wp,gt,meter))
            if i==1:
                writer=csv.DictWriter(fp,fieldnames=entry)
                writer.writeheader()
            writer.writerow(entry)
            fp.flush()
            print(i,len(rows),r['key'],len(gt),'elapsed',round(time.monotonic()-start,1),
                  'peak RSS MB',round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6,1),flush=True)
    print('sealed pass complete')

if __name__=='__main__':
    assert MODE in ('check','run') and os.getpriority(os.PRIO_PROCESS,0)>=10
    verify()
    import asst_b_audio2 as a
    s=a.s
    sys.path[:0]=list(map(str,[V8,V7,BENCH]))
    import solution as sol
    import asst_b_audio_online as v7
    import asst_b_v8_online as v8
    import asst_b_audio3_online as stamp
    import librosa
    from matchmaker_eval import verify_tracking as tracking
    assert Path(sol.__file__).parent==V8 and Path(v7.__file__).parent==V7 and Path(v8.__file__).parent==V8
    assert Path(stamp.__file__).parent==HERE and Path(s.tracker.__file__).parent==V6
    print('mode',MODE,'librosa',librosa.__version__,'numpy',np.__version__,'versions',KEYS)
    if MODE=='check': check()
    else: run()
