"""Insert the A/valid-selected repeated-chord start rule into the v8 copy."""
from pathlib import Path
import json

def add_seed(sol):
    guard,level = json.loads(Path('<scratch>/cpa-audio/followup/seed.json').read_text())
    if level>1: return sol
    sol = sol.replace('        self.rep = AudioReporter', '''        # Repeated chords are ambiguous if the very first attack is clipped.
        p, o = self.pitches, self.offsets
        first = p[:o[1]]
        self.repeated_start = len(self.on) >= 3 and len(first) > 0 and all(
            np.array_equal(first, p[o[j]:o[j+1]]) for j in (1, 2))
        self.seeded = False
        self.rep = AudioReporter''')
    sol = sol.replace('            k = S.si_hmm_step(features[None, :]',f'''            evidence = features
            if self.repeated_start and self.frame < 6 and self.k < 0 and not self.seeded:
                first = self.pitches[:self.offsets[1]]
                if features[first].max() >= {level}:
                    evidence = features.copy()
                    evidence[first] = np.maximum(.9, features[first])
                    self.seeded = True
            k = S.si_hmm_step(evidence[None, :]''')
    if guard:
        sol = sol.replace('        self.seeded = False','        self.seeded = False\n        self.first_match = None')
        sol = sol.replace('            self.frame += 1','''            if self.seeded:
                if k > 0:
                    self.seeded = False
                elif k == 0 and self.first_match is None:
                    self.first_match = self.frame
            self.frame += 1''')
        sol = sol.replace('        return float(self.rep.position())','''        beat = self.rep.position()
        if self.seeded and self.first_match is not None and self.frame - 1 >= self.first_match + 10:
            beat = max(beat, self.on[1])
        return float(beat)''')
    return sol
