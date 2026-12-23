# Run Transkun 2.0 (pretrained) on valid_audio.json -> out/<key>.json + .mid
import json, sys, time, pathlib, torch, moduleconf, soxr, transkun
from transkun.transcribe import readAudio
from transkun.Data import writeMidi
here = pathlib.Path(__file__).parent
pre = pathlib.Path(transkun.__file__).parent / "pretrained"
dev = sys.argv[1] if len(sys.argv) > 1 else "cpu"
items = json.load(open(here.parent / "valid_audio.json"))
if len(sys.argv) > 2: items = items[: int(sys.argv[2])]
conf = moduleconf.parseFromFile(str(pre / "2.0.conf"))["Model"]
model = conf.module.TransKun(conf=conf.config).to(dev)
ck = torch.load(pre / "2.0.pt", map_location=dev)
model.load_state_dict(ck.get("best_state_dict", ck.get("state_dict")), strict=False)
model.eval(); torch.set_grad_enabled(False)
print("params", sum(p.numel() for p in model.parameters()), "device", dev, flush=True)
tot_t = tot_a = 0.0
for it in items:
    t0 = time.perf_counter()
    fs, audio = readAudio(it["audio"])
    dur = len(audio) / fs
    if fs != model.fs: audio = soxr.resample(audio, fs, model.fs)
    est = model.transcribe(torch.from_numpy(audio).to(dev), discardSecondHalf=False)
    dt = time.perf_counter() - t0
    notes = sorted([[float(n.start), int(n.pitch), int(n.velocity), float(n.end)] for n in est if n.pitch > 0])
    json.dump({"notes": notes}, open(here / "out" / f"{it['key']}.json", "w"))
    writeMidi(est).write(str(here / "out" / f"{it['key']}.mid"))
    tot_t += dt; tot_a += dur
    print(f"{it['key']}\t{len(notes)} notes\t{dur:.1f}s audio\t{dt:.1f}s", flush=True)
print(f"TOTAL audio {tot_a:.1f}s processing {tot_t:.1f}s RTF {tot_t/tot_a:.3f}")
