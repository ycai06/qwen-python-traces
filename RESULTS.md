# Qwen4 local baseline

The first 20 pairs exhausted the 64-token budget in all 40 replies. That exploratory check was stopped early. A second pass enforced the output structure while leaving the numerical values up to the model.

| Prompt | Final value correct | Format correct | Generated tokens | Wall seconds | Correct/min |
|---|---:|---:|---:|---:|---:|
| Direct | 7/100 | 100/100 | 201 | 69.85 | 6.01 |
| Five intermediate values and final answer | 4/100 | 100/100 | 1,943 | 114.25 | 2.10 |

No constrained response was truncated. The two sets of correct answers were disjoint. Neither prompt beat always returning zero (8 correct), the most common training answer. Guessing uniformly in each legal remainder range has an expected score of 7.71. This development sample cannot establish a general advantage for either prompt.

All 100 traces missed the very first intermediate value. In 43, the first prediction equaled the initial value of b. A next control should show a worked example distinguishing the initial value from the first update and explicitly check the reasoning mode. The grammar may interfere with a model that normally explains its answer before emitting an integer. This is not evidence that training will help.

## Replay

```sh
sha256sum --check SHA256SUMS
python3 score.py constrained.jsonl
python3 controls.py
```

The [exploratory responses](pilot.jsonl) and [constrained records](constrained.jsonl) are from one RTX 5080 with CPU expert offload, Qwen4-35B-A3B UD-Q4_K_XL and llama.cpp build 1579b02 using the [study server](https://github.com/ycai06/qwen-serving-study/tree/fb878c73f15b2db9f4fdec2bd68e7b65097e39c7) in stock mode. All constrained requests reported zero cached tokens. Times cover sequential local HTTP requests after warmup, excluding model load. The initial exploratory process was interrupted after 40 saved responses. The runner now caps this arm at 20 pairs. Only development examples were evaluated.

## Worked example diagnostic

On the first 20 shuffled development IDs, add one example from the same training family and clarify that the initial value is excluded. The grammar, generation limits and request order stay fixed. This was a post-hoc prompt change following inspection of these development cases.

| Arm | Original correct | With example | First update correct with example |
|---|---:|---:|---:|
| Direct | 1/20 | 0/20 | N/A |
| Trace | 2/20 | 4/20 | 0/20 |

No complete trace matched in either condition. Four correct final answers with wrong intermediate values offer weak evidence for learning the computation. Before training on five iterations, check one assignment in isolation and compare unconstrained reasoning with an adequate output budget. No weights changed.

Replay with `python3 compare.py`. To regenerate the [worked responses](worked.jsonl), use `python3 pilot.py --worked` in a fresh output directory containing the scripts and no prior response file. The independent trace test instruments only generator-owned code and verifies all 6,620 intermediate values.
