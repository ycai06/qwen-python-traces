# Qwen4 Python execution study

Can a five-number execution trace improve the number of correct Python outputs per minute? This is a synthetic pilot on Qwen4-35B-A3B. No trained adapter is claimed.

## Generate and check data

```sh
python3 prepare.py
python3 -m unittest
```

The generator builds only fixed integer operations and checks each final answer with CPython. It never runs model output. The 1,024 training and 100 development programs share four templates with different constants. The 200 test programs use four different expressions in the same loop structure. The files are deterministic and generated locally. Training messages contain either a single integer or the five successive values of b followed by the final answer.

## Local experiment

Use Python 3.11+ on Linux with the [serving study](https://github.com/ycai06/qwen-serving-study) cloned in a sibling directory named `qwen-serving-study`. Its server build is expected at `.work/build/bin/llama-server`. Set `QWEN_GGUF` to the first Qwen4 UD-Q4_K_XL shard. Run from a fresh working directory with this repository as the current directory.

```sh
python3 pilot.py
python3 pilot.py --constrained
python3 score.py constrained.jsonl
```

The exploratory prompt check uses 20 pairs. The constrained follow-up uses all 100 development programs, including those 20, with a fixed output grammar per arm. Both use greedy decoding and a 64-token limit. Order alternates by pair. A cutoff receives no credit. A correct final line and an exact execution trace are scored independently. The grammar restricts answers to one or two digits, so this measures performance with known output structure. No general Python benchmark result follows.
