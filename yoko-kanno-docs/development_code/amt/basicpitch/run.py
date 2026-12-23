# Run basic-pitch (ONNX backend) on valid_audio.json -> out/<key>.json + .mid
import json, sys, time, pathlib, librosa
import basic_pitch
from basic_pitch.inference import predict, Model
here = pathlib.Path(__file__).parent
items = json.load(open(here.parent / "valid_audio.json"))
if len(sys.argv) > 1: items = items[: int(sys.argv[1])]
model = Model(pathlib.Path(basic_pitch.__file__).parent / "saved_models/icassp_2022/nmp.onnx")
tot_t = tot_a = 0.0
for it in items:
    t0 = time.perf_counter()
    _, midi, events = predict(it["audio"], model)
    dt = time.perf_counter() - t0
    notes = sorted([[float(s), int(p), int(round(127 * a)), float(e)] for s, e, p, a, _ in events])
    json.dump({"notes": notes}, open(here / "out" / f"{it['key']}.json", "w"))
    midi.write(str(here / "out" / f"{it['key']}.mid"))
    dur = librosa.get_duration(path=it["audio"])
    tot_t += dt; tot_a += dur
    print(f"{it['key']}\t{len(notes)} notes\t{dur:.1f}s audio\t{dt:.1f}s", flush=True)
print(f"TOTAL audio {tot_a:.1f}s processing {tot_t:.1f}s RTF {tot_t/tot_a:.3f}")
