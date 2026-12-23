# Team Yoko Kanno: documentation, code and results

**Start here:** open [DOCUMENTATION.md](DOCUMENTATION.md) (or `DOCUMENTATION.pdf`). It explains everything in simple English: the task, both followers, all
versions, all 24 tests, the failures and the final results.

Branch: <https://github.com/omarjku/matchmaker_benchmark/tree/yoko-kanno-docs>

| Our follower | Hidden test: pieces followed | Mean error |
|---|---|---|
| Audio | 146 of 146 | 0.0160 beats |
| MIDI | 146 of 146 | 0.0097 beats |

## What is where

| Path | Content |
|---|---|
| [`DOCUMENTATION.md`](DOCUMENTATION.md) | the complete guide |
| [`../submissions/yoko-kanno-audio`](../submissions/yoko-kanno-audio) | submitted audio follower |
| [`../submissions/yoko-kanno-midi`](../submissions/yoko-kanno-midi) | submitted MIDI follower |
| [`hybrid_tests`](hybrid_tests) | hybrid tests for Furi's comparison study |
| [`runs`](runs), [`results`](results) | saved predictions and test results |
| [`development_code`](development_code) | all scripts and lab notes from the development |

## Check our numbers in one minute

```bash
pip install -r requirements.txt
python check_numbers.py
```

This needs no music data. It calculates the main numbers again and stops if one is different from the guide.
