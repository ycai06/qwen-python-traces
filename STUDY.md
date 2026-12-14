# What changes when Qwen has room to calculate?

For these five-iteration programs, use the table prompt if you want an inspectable trace. For a shorter response with high observed accuracy, the open-ended prompt is a reasonable starting point. The shortest prompt by generated length sacrificed 40 correct answers per 100 programs relative to open-ended solving.

## Matched development results

| Prompt | Correct out of 100 | Exact trace and answer | Generated tokens | Correct / 1,000 tokens | Correct / min |
|---|---:|---:|---:|---:|---:|
| Open-ended (`direct`) | 89 | — | 31,761 | 2.802 | 1.125 |
| State table (`table`) | 94 | 92 | 40,215 | 2.337 | 0.939 |
| Short calculations (`compact`) | 49 | 43 | 11,440 | 4.283 | 1.502 |

The table won 11 pairs and lost 6 against open-ended solving. A two-sided exact McNemar test gives p = 0.332. This sample leaves the size and direction of an accuracy advantage uncertain. Compact won 3 pairs and lost 43. Its higher throughput comes with many more wrong answers. This follow-up ran separately after the initial comparison started, so machine load can affect the timing comparison. No responses were cut off. All 400 development replies had parseable final lines.

A separate diagnostic moved the return inside the loop. Qwen answered **99/100** of these first-update questions correctly. The earlier constrained study missed the first entry of every five-value trace. The new prompts allow visible working, remove the grammar and raise the token budget together. The diagnostic also changes the program. These results cannot isolate the effect of any single change.

### Where execution breaks down

| Prompt | a+x | a*x+b | a-b+x | a^x |
|---|---:|---:|---:|---:|
| Open-ended | 25 | 24 | 24 | 16 |
| Table | 24 | 23 | 25 | 22 |
| Compact | 11 | 13 | 22 | 3 |

Each column contains 25 programs. Python's `^` is bitwise XOR. Nine of the eleven open-ended errors came from this family.

| Correct prefix through iteration | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|
| Table | 97 | 96 | 95 | 94 | 92 |
| Compact | 76 | 67 | 45 | 43 | 43 |

The largest compact drop came at iteration three. In [dev-16](results/compact.jsonl#L1), the first two updates are correct. At step three the model uses 6, the previous x, in place of 0, the first updated b. This gives (6 + 12) % 9 = 0 where Python gives (0 + 12) % 9 = 3. Recording both old variables makes this particular mistake easier to inspect. The example alone cannot explain the other failures.

## Transfer to different expressions

On [20 test programs](results/transfer.jsonl), open-ended solving got **18/20** and compact got **9/20**. Nine pairs favored open-ended solving and none favored compact. Compact had six jointly correct traces and answers. Throughput was 1.157 and 1.268 correct per minute respectively. Both arms ran interleaved with the same 1,024-token cap. This exploratory subset has five cases each for `a*x-b`, `b-x`, `a+2*x` and `(a+x)^b`. The loop structure is unchanged. These 20 IDs have now been evaluated and should be excluded from any future untouched test set. The table prompt has no transfer score.

## Repeat check

After the transfer run, the first balanced block of four development programs was repeated for [open-ended and compact](results/repeat.jsonl) and [single-update](results/single-repeat.jsonl) prompts on the same server. All 12 regenerated texts and stop reasons matched the originals exactly. Replay compares these by request hash and excludes repeats from all accuracy and throughput numbers. This small check does not establish reproducibility across builds or hardware.

## Protocol

The study builds on [scratchpads for program execution](https://arxiv.org/abs/2112.00114) and the output prediction task in [CRUXEval](https://arxiv.org/abs/2401.03086). This is a prompting experiment on synthetic programs. No training or external benchmark scoring was performed.

* The [runner](study.py) shuffles each family with seed 2026, samples balanced blocks of four and rotates prompt order. The [first run](results/long.jsonl) interleaves single, direct and table. The [compact run](results/compact.jsonl) uses the same IDs. Direct allows the model to choose its own working, including traces.
* Each full loop gets 1,024 tokens. Single gets 384. Temperature is zero, seed 42, prompt caching requested off and thinking requested off. No development reply contained a nonempty separate reasoning field. Visible explanations are allowed.
* A normal stop and a final line matching `ANSWER: n` earn answer credit if n matches CPython. For trace prompts, the preceding nonempty line must match `TRACE: n,n,n,n,n` for trace credit. Spaces around commas are accepted. After inspecting early development replies, the scorer was changed to allow blank lines between these markers. Strict adjacency held for 91 table and 100 compact replies. The scorer checks reported values, leaving intermediate prose and arithmetic ungraded.
* Every request is hashed and replay checks order, IDs, prompt configuration, usage and duration. The run label is supplied by the operator. File checksums preserve the captured records. No model output is executed.
* Times include sequential HTTP requests on a shared CPU after warmup. The earlier GPU-offload timings are unsuitable for a speed comparison. Paired tests use discordant final answers under a fair binomial null and are exploratory. The programs share templates and the development set informed prompt design.

## Reproduce

For offline replay from the repository root, use Python 3.11+ and the standard library.

```sh
sha256sum --check SHA256SUMS
python3 -m unittest
python3 replay.py
```

For new inference, set QWEN_GGUF to the first Qwen4-35B-A3B UD-Q4_K_XL shard. The recorded server was llama.cpp b12977-1579b0254 on Linux. Run in a separate terminal with the model loaded before starting the clients.

```sh
CUDA_VISIBLE_DEVICES="" nice -n 12 llama-server --model "$QWEN_GGUF" \
  --host 127.0.0.1 --port 18347 --jinja --reasoning-format deepseek \
  --ctx-size 4096 --fit off --n-gpu-layers 0 --parallel 1 \
  --threads 8 --threads-batch 8 --alias qwen4
```

Use fresh paths for new measurements. Warm up once with an unrelated request. Repeat a command to resume a complete JSONL prefix. Use only one writer per file. A partial final line needs inspection before resuming.

```sh
mkdir -p runs
label=UD-Q4_K_XL-b12977-cpu
python3 study.py runs/new.jsonl --run "$label"
python3 analyze.py runs/new.jsonl --run "$label"
python3 study.py runs/short.jsonl --run "$label" --arms compact
python3 analyze.py runs/short.jsonl --run "$label" --arms compact
python3 study.py runs/check.jsonl --run "$label" --split test --count 20 --arms direct compact
python3 study.py runs/repeat-pair.jsonl --run "$label" --count 4 --arms direct compact
python3 study.py runs/repeat-single.jsonl --run "$label" --count 4 --arms single
```
