# How much of a Python loop should Qwen write down?

The shorter table cut generated tokens by **49.5%** compared with the earlier table on 180 previously unused programs. Each got 170 correct. If the goal is the best observed final-answer score, open-ended solving got 175. If the goal is a checkable trace, the short table gave 169 exact traces with correct answers and the highest aggregate throughput.

[Evaluation plan](PROTOCOL.md) · [Raw responses](results/state/state-test.jsonl) · [Machine-readable results](results/state/summary.json) · [Inspect a failure](ERRORS.md#follow-one-mistake-through-the-holdout)

## Held-out results

| Prompt | Final correct | Trace and answer correct | Generated tokens | Correct / 1,000 generated tokens | Correct / minute |
|---|---:|---:|---:|---:|---:|
| Open-ended (`direct`) | 175/180 | — | 60,073 | 2.91 | 1.442 |
| Full table (`table`) | 170/180 | 168/180 | 78,971 | 2.15 | 1.066 |
| Short table (`rows`) | 170/180 | 169/180 | 39,871 | 4.26 | 1.971 |

All 540 answers and all 360 requested traces parsed. No response hit the token cap. Open-ended solving lets Qwen choose its own working, which can include a trace.

The two tables each won eight of their 16 disagreements. The paired accuracy difference was zero percentage points, with a 95% bootstrap interval from −4.44 to +4.44 points and a two-sided exact McNemar p-value of 1. **Equal totals leave room for meaningful accuracy differences.** The short table's joint trace-and-answer score was 0.56 points higher, with an interval from −3.89 to +5.56 points.

Relative to open-ended solving, the short table won four and lost nine pairs. Its accuracy difference was −2.78 points (95% interval −6.67 to +1.11). The prompts were compared on the same programs. The intervals resample matched programs within each of four fixed expressions 10,000 times with seed 2026. They do not capture uncertainty about other models, templates or hardware.

### What changed in the prompt?

The [short table](study.py) makes the state handoff explicit. Each new row takes its starting values from the prior row's old and new b. It asks for arithmetic through the remainder, reminds the model what XOR means, and limits commentary. The original table asked for arithmetic before modulo. Several instructions changed together, so their individual contributions remain unknown.

| Expression before modulo | Open-ended | Full table | Short table |
|---|---:|---:|---:|
| `a*x-b` | 45 | 40 | 43 |
| `b-x` | 45 | 45 | 45 |
| `a+2*x` | 45 | 45 | 45 |
| `(a+x)^b` | 40 | 40 | 37 |

Each column has 45 attempts per expression. All five open-ended misses involved XOR. The short table still missed eight XOR programs despite its explicit reminder.

### Where wrong values came from

For each reported b, [the audit](transitions.py) replays one transition from the state implied by earlier reported values. It checks whether an update follows from those values and separately whether it matches the reference execution. This describes the output sequence. It cannot reveal the model's internal computation.

| Out of 900 updates per prompt | Full table | Short table |
|---|---:|---:|
| Follows reported state and matches reference | 864 | 875 |
| Follows reported state but differs from reference | 13 | 12 |
| Breaks reported state and differs from reference | 22 | 13 |
| Breaks reported state and returns to reference | 1 | 0 |

In 10 of the short table's 11 imperfect traces, just one update broke the local rule. The [walkthrough for test-124](ERRORS.md#follow-one-mistake-through-the-holdout) shows how an incorrect remainder in the full table propagated to three later values.

### Timing

The short table produced **1.85×** as many correct answers per minute as the full table (95% interval 1.73–1.97×). Its generated-token ratio was 0.505 (0.476–0.537). The ratio of correct answers per minute to open-ended solving was 1.37× (1.30–1.43×). Aggregate throughput and typical latency tell different stories. Open-ended solving had a lower median request time, but some requests ran much longer.

| Request latency | Median | 95th percentile |
|---|---:|---:|
| Open-ended | 26.55 s | 81.80 s |
| Full table | 46.95 s | 92.80 s |
| Short table | 28.23 s | 34.06 s |

The [timing replay](timing.py) uses nearest-rank percentiles. Short rows finished sooner on 151 of 180 pairs against the full table and 83 against open-ended solving.

The CPU was shared with other work. The client terminated after 285 completed requests. Its next request was canceled and the run resumed from the validated prefix. Only completed requests enter the timings. Server load, the canceled request and the gap between clients are excluded. The short table's throughput advantage over the full table was 1.84× on the first 95 programs and 1.86× on the remaining 85. These timing intervals resample programs from one run. They do not measure repeat-to-repeat machine variability.

## How the short table was selected

The [development screen](results/state/state-dev.jsonl) compared reporting only the updated pair of variables with showing a substituted equation. The [short table follow-up](results/state/state-rows.jsonl) came afterward. All prompts used the same 100 development programs as the [earlier study](STUDY.md).

| Development prompt | Correct | Exact trace and answer | Generated tokens |
|---|---:|---:|---:|
| Updated variables only | 21 | 13 | 14,679 |
| Updated pair with equation | 70 | 62 | 16,490 |
| Short table | 93 | 93 | 20,445 |
| Earlier full table | 94 | 92 | 40,215 |

The development screen informed prompt selection. The [frozen protocol](PROTOCOL.md) skipped the 20 test programs used previously and rotated the three selected prompts across the remaining 180. All 200 original test programs have now been evaluated. New confirmatory studies will need fresh cases.

## Does a longer loop change earlier predictions?

The [length experiment](results/state/lengths.jsonl) used 48 new base programs across all eight expressions. For each, the three- and five-step programs use prefixes of the nine-step input list. Initial state, expression and modulus stay fixed. Each length appears equally often in each request position within every expression. The short table instruction adapts the row count and trace length. All 144 outputs parsed.

| Iterations | Correct | Exact trace and answer | Generated tokens | Correct / minute |
|---|---:|---:|---:|---:|
| 3 | 44/48 | 44/48 | 6,550 | 2.900 |
| 5 | 45/48 | 44/48 | 10,208 | 2.028 |
| 9 | 44/48 | 42/48 | 17,162 | 1.233 |

The first three predictions agreed on 45 of 48 matched three- and nine-step pairs. The first five agreed on 46 of 48 five- and nine-step pairs. Agreement includes shared errors. Longer inputs and changed instructions can both affect the output. This small exploratory sample provides limited evidence about length generalization.

## Repeatability

The first 16 holdout programs were rerun with all three prompts, followed by the first 16 development programs with the short table. All [48 holdout replies](results/state/repeat.jsonl) and [16 development replies](results/state/dev-repeat.jsonl) reproduced the original text and stop reason exactly. This tests a single server, checkpoint and decoding configuration. Repeats are excluded from all accuracy and efficiency estimates.

Across the development screen, holdout, length check and repeats, the server reported 1,048 completed responses and 283,564 generated tokens. The sum of completed request times was 35,530 seconds. Warmup and the aborted request are excluded.

## Reproduce

Use the offline commands in the [README](README.md). To regenerate responses, use Linux with Python 3.11+, llama.cpp b12977-1579b0254 and Qwen4-35B-A3B UD-Q4_K_XL. Set `QWEN_GGUF` to the first shard and `LLAMA_SERVER` to the binary if it is outside PATH. Run `./serve_cpu.sh --dry-run` to inspect paths and `./serve_cpu.sh` to start the local server. Warm it up with one unrelated request. Then use a separate terminal in the repository root.

```sh
mkdir -p runs
label=UD-Q4_K_XL-b12977-cpu
python3 study.py runs/state-dev.jsonl --run "$label" --arms state equation
python3 study.py runs/state-rows.jsonl --run "$label" --arms rows
python3 study.py runs/state-test.jsonl --run "$label" --split test --offset 20 --count 180 --arms direct table rows
python3 analyze.py runs/state-test.jsonl --run "$label" --split test --offset 20 --count 180 --arms direct table rows
python3 study.py runs/state-lengths.jsonl --run "$label" --split lengths --count 48 --arms rows
python3 analyze.py runs/state-lengths.jsonl --run "$label" --split lengths --count 48 --arms rows
python3 study.py runs/state-repeat.jsonl --run "$label" --split test --offset 20 --count 16 --arms direct table rows
python3 study.py runs/state-dev-repeat.jsonl --run "$label" --count 16 --arms rows
```

A run label describes the operator's setup. A request hash validates the payload, without attesting to server identity. Start with fresh paths or repeat the same command to resume. The Linux runner locks the output file against cooperating writers and syncs each completed line to disk. Keep the file in place while it is open. An interrupted in-flight request may run again. Inspect any unterminated last line before resuming.

This experiment draws on [Show Your Work](https://arxiv.org/abs/2112.00114) and [Execution Tuning](https://arxiv.org/abs/2503.05703). We fixed the weights and studied prompt formats. The synthetic loops do not measure general Python ability or performance on CRUXEval.
