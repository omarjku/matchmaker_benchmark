"""Dev / sealed-test split of the external pool, by COMPOSITION (no piece in both).
Compositions already looked at (the first 40 picks) go to dev. Run once; never edit."""
import csv, hashlib, json, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from test_external import EXT, pick

rows = [r for r in csv.DictReader(open(EXT / "nasap_selected.csv"))
        if r["robust_note_alignment"] in ("1", "1.0", "True") and not r["flags"]]
comp = lambda r: r["piece_id"].rsplit("/", 1)[0]
seen = {comp(r) for r in pick(40)}
rest = sorted({comp(r) for r in rows} - seen)
random.Random(7).shuffle(rest)
test_c = set(rest[: len(rest) // 2])
split = {"dev": sorted(r["piece_id"] for r in rows if comp(r) not in test_c),
         "test": sorted(r["piece_id"] for r in rows if comp(r) in test_c)}
out = EXT / "_runs" / "split.json"
out.write_text(json.dumps(split, indent=1))
print({k: len(v) for k, v in split.items()}, "test compositions", len(test_c), "sha256", hashlib.sha256(out.read_bytes()).hexdigest()[:16])
