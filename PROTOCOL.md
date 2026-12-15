# State tracking follow-up protocol

Frozen before measuring the remaining test programs. This is a local analysis plan, not an externally registered trial.

## Question and selection

Can shorter rows retain useful state while reducing generation cost? Development screening compared three new prompts on the prior 100 development programs. State alone had 21 correct answers, a worked equation format had 70, and concise rows had 93 with 20,445 generated tokens. The last prompt advances to the comparison. Earlier results informed its design. The prompt changes several instructions together, including an XOR reminder, so this comparison cannot attribute effects to one instruction.

## Evaluation

Use the same CPU server setup as [the first study](STUDY.md#reproduce). Leave the 20 previously used test IDs out by skipping five balanced blocks in the frozen shuffle. Target the remaining 180 programs, 45 per expression. Rotate order within each program. Use one sequential request per prompt with the same 1,024-token limit, greedy decoding, no grammar, and no retries for incorrect or truncated answers. In case of resource interruption, retain only the largest complete prefix of four-program blocks and report coverage. No prompt or scoring edits based on test outcomes.

```sh
python3 study.py runs/state-test.jsonl --run UD-Q4_K_XL-b12977-cpu --split test --offset 20 --count 180 --arms direct table rows
```

Primary comparison is rows versus table. Report paired final accuracy difference, two-sided exact McNemar test, joint exact trace and answer, generated tokens and correct answers per minute. Report 95% percentile intervals for paired differences and efficiency ratios using 10,000 paired program resamples stratified by expression, seed 2026. A nonsignificant result cannot establish equivalence. Compare with direct solving secondarily. Treat family splits and local transition checks as exploratory. Final and trace parsing match the earlier replay. Keep every program in the denominator even if its response fails parsing. Missing traces have no classifiable individual transitions.

The four expressions are fixed, synthetic and structurally similar to development. Inference concerns variation across programs in this mixture. Timing is a snapshot of shared hardware. No general Python, training or mechanistic claim follows.
