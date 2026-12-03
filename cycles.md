# Cycles: semeval2027-task05-compartment
One card per cycle (one hypothesis, one release/round). Append only. The paper's ablation table is built from these.

```
## C<n> · <date> · release <tag>
H: <one sentence> | kill if: <criterion>
Run: <config diff vs C<n-1>>, seeds=<n>, GPU-h=<x> (ledger: <spent>/<envelope>)
Result: dev <metric> mean±CI vs baseline <b> and vs best-so-far <c>
Why: <1-2 lines: error slice or critic finding; write "unexplained" if so>
Decision: continue | pivot | park | promote   -> next H: <one line>
Needs user: none | <exact question>
```

## C0 · 2026-12-03 · local (no release)
H: lexical/target-only floors set the bar a context model must beat | kill if: n/a (reference numbers)
Run: grouped 5-fold by target x seeds 42/123/2024, CPU only (about 40 s), `python -I scripts/run_floors.py`; GPU-h=0 (ledger: 0/-)
Result (target-level Spearman mean±SD over 3 seeds; ctx = context-level Spearman; rmse at context level):
| set | constant | char ridge on target string | char ridge on parts (best floor) | oracle target mean (upper bound, uses test gold) |
|---|---|---|---|---|
| en-nn | 0 / rmse 0.945 | 0.340±0.035 | 0.382±0.019 (ctx 0.318, rmse 0.907) | 1.0 (ctx 0.781, rmse 0.507) |
| de-nn | 0 / 0.930 | 0.452±0.008 | 0.471±0.009 (ctx 0.423, rmse 0.772) | 1.0 (ctx 0.849, rmse 0.368) |
| en-pv | 0 / 1.091 | 0.319±0.030 | 0.324±0.033 (ctx 0.235, rmse 1.068) | 1.0 (ctx 0.702, rmse 0.756) |
| de-pv | 0 / 1.072 | 0.022±0.036 | -0.035±0.056 (ctx -0.043, rmse 1.175) | 1.0 (ctx 0.798, rmse 0.640) |
Per output (parts ridge, target rho): EN NN mod 0.354 / head 0.411, DE NN mod 0.244 / head 0.698. Within-target correlation of these floors is 0 by construction (they see only the target). Source: results/floors/summary.json.
EDA (training files; var share = fraction of rating variance between targets; ctx/target = mean contexts per target):
| set | rows | targets | ctx/target | mean±sd rating | between-target var share | mean annot. std | dup texts |
|---|---|---|---|---|---|---|---|
| en-nn | 3480 | 444 | 7.8 | mod 3.66±1.00, head 3.91±0.89 | 0.74 / 0.68 | 1.44 | 4 |
| de-nn | 3298 | 461 | 7.2 | mod 4.32±0.69, head 3.60±1.17 | 0.77 / 0.88 | 0.97 | 0 |
| en-pv | 1557 | 158 | 9.9 | 2.46±1.09 | 0.52 | 1.53 | 1 |
| de-pv | 1490 | 158 | 9.4 | 2.63±1.07 | 0.64 | 1.49 | 0 |
Why: target identity explains 52-88% of the variance, so the context-level headroom is small for NN and larger for PV; char n-grams of the part strings carry real signal for NN (esp. DE head) and none for DE PV.
Decision: continue -> C1 (does a fine-tuned encoder with span pooling beat these floors under the same folds)
Needs user: the Codabench items in STATUS.md (metric, format, rules, data delivery to Kaggle)

## C1 · 2026-12-03 · release c1-night-001 (PREPARED, not released)
H: a fine-tuned multilingual encoder with span pooling of the target in context beats the best light floor on grouped-CV target-level Spearman by more than 1 seed SD | kill if: the best fine-tuned arm (not the frozen+ridge arm) does not beat the best light floor (the better of ridge on target string / on parts) by more than max(SD of the arm over 3 seeds, SD of the floor) on language-averaged target-level Spearman for BOTH NN and PV -> park fine-tuning and write up the floors (decided in-session, `KILL_VERDICT.txt`; a task that passes is continued alone)
Run: stage `c1_night`, 2 sessions on 2xT4 (one worker per GPU, jobs claimed dynamically, seed-major order, fold-level resume, time guard at budget 7.5 h minus 15 min), seeds 42/123/2024, grouped 5-fold by target (same folds as C0), regression heads (NN modifier+head jointly, PV one), z-scored targets, MSE, fixed 4 epochs (3 for large), lr 2e-5 (1e-5 large) + head lr 5e-4, batch 16, max_len 128, fp16 autocast, word embeddings frozen, gradient checkpointing for large. Pooling variants: span (mean over target-span tokens: [full|part1|part2]; context-only input) and cls (input "target [SEP] context", [CLS] only; our reading of "mention-free CLS" **[unverified]**). Scopes: 4 per-(language,task) models + 1 multilingual model (shared encoder, task-specific heads, all four sets). Frozen encoder + ridge floor (last-4-layer mean, span pooled) per model.
- Session 1: frozen xlmr-base; xlmr-base span+cls x 3 seeds x 5 scopes (30 jobs); then xlmr-large span seeds 42, 123 (10 jobs, tail, run only if time remains).
- Session 2: frozen mdeberta-v3-base; mdeberta span+cls x 3 seeds x 5 scopes (30 jobs); then xlmr-large span seed 2024 (5 jobs, tail). If mdeberta's fast tokenizer is unavailable its jobs are skipped and the tail runs.
GPU-h (UNMEASURED estimate): xlmr-base about 65 GPU-min per (variant, seed) for 5 scopes, so about 6.5 GPU-h; large about 2.5 GPU-h per seed; mdeberta about 11 GPU-h. Per session about 9-11 GPU-h = 4.5-5.5 h wall on 2 GPUs; total about 20 GPU-h (ledger: see gpu-ledger.md). Truncated sessions still hold complete early seeds.
Result: pending
Why: pending
Decision: pending
Needs user: how the gated training data gets to Kaggle (STATUS.md next step 1)
