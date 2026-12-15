# Inspect matched responses

From the repository root, run the offline browser with Python 3.11 or newer. No model, server or network is needed. Start by finding disagreements, then pick a program ID to inspect its code and each update.

```sh
python3 inspect_errors.py --kind split
python3 inspect_errors.py --id dev-17
python3 inspect_errors.py --arms compact rows --first-step 3 --limit 3
python3 inspect_errors.py --arms rows --kind format --raw
python3 inspect_errors.py --dataset transfer --kind split --json --limit 0
python3 inspect_errors.py --dataset holdout --arms direct table rows --kind split
python3 inspect_errors.py --dataset lengths --first-step 6
```

The default development comparison uses `table` and `rows`. Development also offers `direct`, `compact`, `equation` and `state`. The original 20 transfer programs have `direct` and `compact`. The 180-program holdout has `direct`, `table` and `rows`. The length experiment has only `rows` with IDs such as `length-0-9`, where 9 is the loop length. The isolated single update answers a different question and is excluded. The browser validates the entire schedule of each selected file before displaying matches.

## Reading the output

The status beside each answer grades the final integer. In the detailed view, old a and b are inferred from the reported trace using Python's simultaneous assignment. **Expected** is the next b implied by that state. **Gold** is the next b from the reference run. The audit checks reported values and leaves prose and arithmetic expressions ungraded.

| Transition | Matches expected | Matches gold |
|---|---|---|
| consistent | yes | yes |
| propagated | yes | no |
| rejoined | no | yes |
| violation | no | no |

For `dev-17`, both table prompts give 15 instead of 1 on the first update. These differ by the modulus 14. The table prompt returns to the reference values by step two. The shorter rows prompt makes a new error at step three, then follows its own incorrect state consistently for the last two steps.

## Follow one mistake through the holdout

The two table prompts disagreed on final correctness for 16 of 180 programs. Each prompt won eight. Eleven disagreements involved `(a+x)^b` and five involved `a*x-b`. List all 16, narrow the search to a first mismatch at step two, then inspect the one remaining program.

```sh
python3 inspect_errors.py --dataset holdout --kind split --limit 0
python3 inspect_errors.py --dataset holdout --kind split --first-step 2
python3 inspect_errors.py --dataset holdout --id test-124 --raw
```

In `test-124`, the update is `a, b = b, (a*x-b) % 14`. Both prompts get the first update right. At step two the [table response](results/state/state-test.jsonl#L383) gives `10 | 11 | 6 | (11*10 - 6) = 104 | 10`. Its arithmetic reaches 104 correctly, but `104 % 14` is 6. The browser marks the reported 10 as a **violation**.

Now read step three. Using the reported state gives `(6*2 - 10) % 14 = 2`. Using the reference state gives `(6*2 - 6) % 14 = 6`. The reported 2 is **propagated**, as are the last two updates. One incorrect remainder explains four mismatched values. The [rows response](results/state/state-test.jsonl#L384) shows the remainder explicitly and returns 2 with the exact trace `6,6,6,8,2`.

## Compare short and long loops

The three- and nine-step replies agreed on their first three values in 45 of 48 pairs. On [program 19](results/state/lengths.jsonl#L52-L53), the short reply gives the correct `8,8,3` while the long reply starts with `8,9,3`. From step three onward, `a` in `(a^x) % 22` holds the value of `b` from two steps earlier. The mistake at step two propagates through steps four, six and eight. Step nine still returns the correct 0. Of the 44 correct nine-step answers, only this one and [program 41](results/state/lengths.jsonl#L126) had an incorrect prefix.

```sh
python3 inspect_errors.py --dataset lengths --id length-19-3
python3 inspect_errors.py --dataset lengths --id length-19-9
python3 inspect_errors.py --dataset lengths --kind lucky
```

## Filtering

Use `--kind answer` for failed answers, `trace` for a parsed trace with a wrong number, `lucky` for a correct answer despite a wrong number in the trace, `format` for missing markers or cutoffs, and `split` for differences in final correctness. The default `error` includes any answer, trace or format failure. Selecting an ID defaults to `all`.

`--first-step N` selects the first mismatch with gold, counting from one. Missing traces have no first mismatch. A match in one selected prompt includes its peers for comparison. The first ten matching programs appear by default. Use `--limit 0` for all matches, `--json` for structured detail and `--raw` to include escaped response text.
