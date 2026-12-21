# Qwen4 Python execution study

How much state should a language model write down while following a Python loop? On 180 held-out programs, **a shorter table cut generated tokens by 49.5%**. Both table prompts got 170 answers right. They missed different programs, and equal totals do not establish equal accuracy.

| Qwen4-35B-A3B prompt | Correct | Exact trace and answer | Generated tokens | Correct / min |
|---|---:|---:|---:|---:|
| Open-ended | 175/180 | — | 60,073 | 1.442 |
| Full table | 170/180 | 168/180 | 78,971 | 1.066 |
| Short table | 170/180 | 169/180 | 39,871 | 1.971 |

Open-ended solving had the most correct answers and the lowest median latency. The short table had the best aggregate throughput and the most exact traces. Timing covers sequential requests on a shared CPU. These are synthetic integer loops with four held-out expressions. No pretrained weights were updated.

[Read the results and uncertainty](STATE.md) · [Inspect errors](ERRORS.md) · [View the protocol](PROTOCOL.md) · [Browse raw responses](results/state/)

## Replay without a model

On Linux with Python 3.11+ and the standard library, run these from the repository root.

```sh
sha256sum --check SHA256SUMS
python3 -m unittest
python3 state_replay.py
python3 lengths.py
python3 timing.py
```

To see how a single wrong remainder affects the next three updates, run

```sh
python3 inspect_errors.py --dataset holdout --id test-124 --raw
```

[Run fresh inference](STATE.md#reproduce) with llama.cpp, or replay the [earlier development study](STUDY.md) using `python3 replay.py`. The [original constrained baseline](RESULTS.md) used a different decoding setup and hardware configuration.

## Generate and check data

```sh
python3 prepare.py
python3 -m unittest
```

The generator builds only fixed integer operations and checks each final answer with CPython. It never runs model output. The 1,024 training and 100 development programs share four templates with different constants. The 200 test programs use four different expressions in the same loop structure. The files are deterministic and generated locally. Training messages contain either a single integer or the five successive values of b followed by the final answer.

## Earlier constrained experiment

Use Python 3.11+ on Linux with the [serving study](https://github.com/ycai06/qwen-serving-study) cloned in a sibling directory named `qwen-serving-study`. Its server build is expected at `.work/build/bin/llama-server`. Set `QWEN_GGUF` to the first Qwen4 UD-Q4_K_XL shard. Run from a fresh working directory with this repository as the current directory.

```sh
python3 pilot.py
python3 pilot.py --constrained
python3 score.py constrained.jsonl
```

The exploratory prompt check uses 20 pairs. The constrained follow-up uses all 100 development programs, including those 20, with a fixed output grammar per arm. Both use greedy decoding and a 64-token limit. Order alternates by pair. A cutoff receives no credit. A correct final line and an exact execution trace are scored independently. The grammar restricts answers to one or two digits, so this measures performance with known output structure. No general Python benchmark result follows.

## Adapter training status

The CPU check uses a random one-layer Qwen4 MoE with byte inputs to test prompt masking, backpropagation, gradient clipping, adapter updates and serialization. Its losses are **not** performance measurements of the pretrained model.

```sh
python3 prepare.py
python3 train.py --smoke --arm direct --out runs/cpu-direct
python3 train.py --smoke --arm trace --out runs/cpu-trace
```

For a full pass through the generated training examples, add `--steps 1024` to both smoke commands and choose unused output paths. With `OMP_NUM_THREADS=2`, two local passes per arm produced identical loss logs within each arm. The same 1,024 IDs in the same order yielded 2,299 supervised byte-level targets for direct and 13,854 for trace, including end markers. These counts depend on the smoke tokenizer. Measure them again with the pretrained tokenizer before comparing training budgets.

The smoke tests used PyTorch 2.11.0, Transformers 5.27.1 and PEFT 0.22.0. The experimental full path requires bitsandbytes, a compatible GPU and the pinned Hugging Face weights. GPU fit and quantization support remain unverified. The [weight index](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/model.safetensors.index.json) lists about 114 GB before quantization. Some large embeddings may stay unquantized. A 48 GB card is a candidate only.

The proposed pilot targets the final attention layer's query and value projections, following the [Pi adapter configuration](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Pi-LoRA/blob/main/adapter_config.json). The two runs share rank 8, order, learning rate, and example count. Trace targets contain more supervised tokens. Compare each adapter on both prompt styles against the identical unadapted training checkpoint on the same hardware. The local GGUF study alone cannot serve as the control for a different quantization.

## External benchmark boundary

`python3 check_holdout.py` fetches the [CRUXEval dataset](https://github.com/facebookresearch/cruxeval) and checks a pinned digest, 800 unique IDs and exact code overlap with the generated training data. No exact duplicates were found. This does not rule out pretraining contamination or similar programs. The Python expressions in this dataset are never executed by this check. No CRUXEval accuracy result is claimed. Its outputs include lists, strings and tuples, so the two-digit grammar must be removed before running that evaluation.

## Why two scores?

For the first development example the trace response ended in the right integer after predicting the wrong first four values. Counting only the final answer hides this failure. `python3 controls.py` checks the whole prefix at each step and compares against simple post-hoc guesses. The uniform guess uses the known range from zero through modulus minus one. Its expected count is the sum of reciprocal moduli. This is a diagnostic, not a statistical significance test.

## License

MIT, see [LICENSE](LICENSE).
