"""Export sklearn trees and check online parity on A alone."""
from pathlib import Path
import shutil
import sys
import time
import numpy as np
import soundfile as sf
mode = sys.argv[-1]
import asst_b_audio2 as a
live = mode.startswith('live')
if live:
    from asst_b_v8_online import AudioReporter, HarmonicFlux
else:
    from asst_b_audio3_online import AudioReporter, HarmonicFlux
module = 'asst_b_v8_online' if live else 'asst_b_audio3_online' 
s = a.s

def export():
    models,th = a.load_model('live' if live else 'causal')
    assert th==(.45 if live else .5)
    trees = np.zeros((len(models),models[0].n_iter_,2*models[0].max_leaf_nodes-1,5))
    for h,m in enumerate(models):
        for i,(tree,) in enumerate(m._predictors):
            nodes = tree.nodes
            trees[h,i,:len(nodes)] = np.stack([nodes[n] for n in ('feature_idx','num_threshold','left','right','value')],1)
    np.savez_compressed(s.H/(module+'.npz'),trees=trees,bias=[m._baseline_prediction.item() for m in models])

def check():
    models,th = a.load_model('live' if live else 'causal')
    for i,(key,d) in enumerate(s.pieces('A')):
        if i%35: continue
        path,on,O,P = [d[x] for x in ('k','on','O','P')]
        f = np.arange(len(path))
        act = s.C.asst_c.load_onset_activations('ext',key)[0]
        x,k = s.features(on,O,path,f,s.snap(path,on)[1:])
        audio,sr = sf.read(a.paths[key],dtype='float32',always_2d=True)
        audio = audio.mean(1)
        hop = sr//50
        z = a.recent(audio,sr,f,k,P,O)
        rel = d['f']>=0
        delta = abs(z[d['f'][rel]]-np.load(a.work/(key+'.npy'))[rel])
        print(key, 'feature difference', delta.max(), (delta>1e-5).sum(), np.where(delta.max(0)>1e-5)[0])
        assert delta.max() < 1e-5
        x = np.column_stack([x,s.evidence(act,f,k,O,P),z])
        if live:
            extra = a.recent(audio,sr,f+2,k,P,O)[:,[5,6,12,13,19,20,28,29,37,38,46,47]]
            x = np.column_stack([x,extra])
        row = key,x,k,None,on,None,f
        prob = s.predict([row],models)[0]
        if live:
            from asst_b_v8_post import variants
            expected = dict(variants(row,prob,prob,th,{'chord':[.15]}))['chord0.15']
        else:
            expected = a.decide(row,prob,th)
        rep = AudioReporter(on,P,O)
        flux = HarmonicFlux(sr,hop)
        samples = np.pad(audio,(0,8*hop))
        for j in range(7):
            flux.push(samples[j*hop:(j+1)*hop])
        start = time.monotonic()
        out = []
        for j,(idx,v) in enumerate(zip(path.tolist(),act)):
            rep.push(idx,v,flux.push(samples[(j+7)*hop:(j+8)*hop]))
            out.append(rep.position())
        print(key,sr,len(path),'mismatches',sum(expected!=out),'RTF',(time.monotonic()-start)*50/len(path))
        assert np.array_equal(out,expected)

def package():
    src = s.H.parent/'v7_candidate/yoko-kanno-audio'
    dst = s.H.parent/'v8_candidate/yoko-kanno-audio'
    dst.mkdir(parents=True,exist_ok=True)
    for name in ('si_online.py','asst_c_online.py','piano_cnn.py','piano_cnn.npz','requirements.txt'):
        shutil.copyfile(src/name,dst/name)
    for suffix in ('py','npz'):
        name = module+'.'+suffix
        shutil.copyfile(s.H/name,dst/name)
    sol = (src/'solution.py').read_text()
    sol = sol[:sol.index('3. Reporting')] + '''3. Reporting: predict the score event from recent tracker steps, CNN evidence and changes
   in harmonic energy at the pitches of nearby score chords.
''' + sol[sol.index('"""',sol.index('3. Reporting')):]
    sol = sol.replace('from asst_b_audio_online import AudioReporter',f'from {module} import AudioReporter, HarmonicFlux')
    sol = sol.replace('  v7: Assistant B\'s audio reporter (wraps Report2Online)','')
    sol = sol.replace('import sys','import sys\nfrom collections import deque')
    left = sol.index('        self.specs = []')
    right = sol.index('    def __call__',left)
    sol = sol[:left]+"""        self.specs = deque(maxlen=11)
        self.flux = HarmonicFlux(P.SR, HOP)

"""+sol[right:]
    left = sol.index('        self.audio = np.concatenate')
    right = sol.index('        # network output',left)
    sol = sol[:left]+"""        flux = self.flux.push(x[-HOP:])
        self.audio = np.concatenate([self.audio, x[-HOP:]])
        # Consume a hop as soon as the next centred spectrum is available.
        if len(self.audio) >= P.FRAME:
            self.specs.append(P.spec_frame(self.audio[:P.FRAME]))
            self.audio = self.audio[HOP:]
"""+sol[right:]
    sol = sol.replace('return P.network(win)[0, :, 1].astype(np.float32), perf_time','return (P.network(win)[0, :, 1].astype(np.float32), flux), perf_time')
    sol = sol.replace('onset probabilities (88,)','onset probabilities (88,) and harmonic flux')
    sol = sol.replace('if features is not None:', 'if features is not None:\n            features, flux = features')
    sol = sol.replace('else -1, features)','else -1, features, flux)')
    sol = '\n'.join(line.split('  # v7:')[0] for line in sol.split('\n'))
    if live:
        from asst_b_v8_seed import add_seed
        sol = add_seed(sol)
    compile(sol,'solution.py','exec')
    (dst/'solution.py').write_text(sol)
    text = (src/'metadata.yaml').read_text().replace('Between events a causal reporter predicts the next onset from the\n  local tempo and the metre.', 'A causal boosted-tree reporter uses tempo, nearby score notes,\n  CNN probabilities and recent changes in harmonic energy to predict the score event.')
    (dst/'metadata.yaml').write_text(text)

if mode in ('build','livebuild'):
    export()
    check()
if mode in ('package','livepackage'):
    package()
