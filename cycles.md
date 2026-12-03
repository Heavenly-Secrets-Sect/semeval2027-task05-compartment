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

## C1 · 2026-12-03 · release c1-night-001 (commit cbd1e78; ingested 2026-12-03)
H: a fine-tuned multilingual encoder with span pooling of the target in context beats the best light floor on grouped-CV target-level Spearman by more than 1 seed SD | kill if: the best fine-tuned arm (not the frozen+ridge arm) does not beat the best light floor (the better of ridge on target string / on parts) by more than max(SD of the arm over 3 seeds, SD of the floor) on language-averaged target-level Spearman for BOTH NN and PV -> park fine-tuning and write up the floors (decided in-session, `KILL_VERDICT.txt`; a task that passes is continued alone)
Run: stage `c1_night`, 2 sessions on 2xT4 (one worker per GPU, jobs claimed dynamically, seed-major order, fold-level resume, time guard at budget 7.5 h minus 15 min), seeds 42/123/2024, grouped 5-fold by target (same folds as C0), regression heads (NN modifier+head jointly, PV one), z-scored targets, MSE, fixed 4 epochs (3 for large), lr 2e-5 (1e-5 large) + head lr 5e-4, batch 16, max_len 128, fp16 autocast, word embeddings frozen, gradient checkpointing for large. Pooling variants: span (mean over target-span tokens: [full|part1|part2]; context-only input) and cls (input "target [SEP] context", [CLS] only; our reading of "mention-free CLS" **[unverified]**). Scopes: 4 per-(language,task) models + 1 multilingual model (shared encoder, task-specific heads, all four sets). Frozen encoder + ridge floor (last-4-layer mean, span pooled) per model.
- Session 1: frozen xlmr-base; xlmr-base span+cls x 3 seeds x 5 scopes (30 jobs); then xlmr-large span seeds 42, 123 (10 jobs, tail, run only if time remains).
- Session 2: frozen mdeberta-v3-base; mdeberta span+cls x 3 seeds x 5 scopes (30 jobs); then xlmr-large span seed 2024 (5 jobs, tail). If mdeberta's fast tokenizer is unavailable its jobs are skipped and the tail runs.
GPU-h (UNMEASURED estimate): xlmr-base about 65 GPU-min per (variant, seed) for 5 scopes, so about 6.5 GPU-h; large about 2.5 GPU-h per seed; mdeberta about 11 GPU-h. Per session about 9-11 GPU-h = 4.5-5.5 h wall on 2 GPUs; total about 20 GPU-h (ledger: see gpu-ledger.md). Truncated sessions still hold complete early seeds.
Result (grouped 5-fold by target, pooled OOF, mean±SD over seeds 42/123/2024; NN = mean of modifier and head outputs; n=3 for every arm shown; xlmr-large = seeds 42/123 from s1 + 2024 from s2). Run health: HF private-data download OK in both sessions (`hf data files: [4 tsv]`), smoke gate OK, span coverage on the real tokenizers: fallback to [CLS] EN NN 48/3480 (1.4%), DE NN 73/3298 (2.2%), EN PV 0/1557, DE PV 63/1490 (4.2%); no OOM, no collapsed fold (smoke-gate `collapsed` flags are on the 8-example mini run only). The light floors recomputed on Kaggle reproduce C0 exactly (same data). Zips checked: no data TSV, no token.

target_rho | en-nn | de-nn | en-pv | de-pv | avg4 | ctx_rho avg4 | within_rho avg4 | rmse avg4
---|---|---|---|---|---|---|---|---
light floor (best per set) | 0.382±0.019 | 0.471±0.009 | 0.324±0.033 | 0.022±0.036 | 0.300 | - | 0 | -
frozen xlmr-base + ridge | 0.644±0.011 | 0.603±0.003 | crash | crash | - | (NN 0.503) | (NN 0.070) | (NN 0.780)
frozen mdeberta + ridge | 0.704±0.008 | 0.695±0.006 | crash | crash | - | (NN 0.556) | (NN 0.090) | (NN 0.741)
xlmr-base cls, per-lang | 0.544±0.024 | 0.543±0.003 | 0.645±0.046 | 0.490±0.021 | 0.555±0.001 | 0.451 | 0.127 | 0.918
xlmr-base cls, multi | 0.596±0.015 | 0.595±0.003 | 0.664±0.025 | 0.516±0.015 | 0.593±0.002 | 0.501 | 0.158 | 0.885
xlmr-base span, per-lang | 0.640±0.020 | 0.622±0.013 | 0.655±0.034 | 0.559±0.007 | 0.619±0.011 | 0.507 | 0.168 | 0.875
xlmr-base span, multi | 0.652±0.017 | 0.658±0.013 | 0.707±0.022 | 0.589±0.024 | 0.651±0.002 | 0.531 | 0.165 | 0.854
xlmr-large span, per-lang | 0.676±0.008 | 0.668±0.006 | 0.698±0.026 | 0.641±0.025 | 0.671±0.014 | 0.562 | 0.188 | 0.818
**xlmr-large span, multi** | **0.691±0.011** | **0.701±0.015** | **0.730±0.026** | **0.696±0.039** | **0.705±0.017** | 0.593 | 0.197 | 0.797
mdeberta FT (span, cls) | failed | failed | failed | failed | - | - | - | -
oracle target mean (bound) | 1 | 1 | 1 | 1 | 1 | 0.783 (0.781/0.849/0.702/0.798) | 0 | 0.568

Per set, best arm (xlmr-large span multi): ctx_rho 0.555/0.611/0.636/0.571, within_rho 0.118/0.068/0.372/0.231, RMSE 0.765/0.675/0.863/0.885. NN outputs (same arm): EN mod 0.681 head 0.700; DE mod 0.576 head 0.827 (DE modifier is the weak output everywhere). Full per-set/per-output tables: `report.json` in the zips; runs.csv rows `C1-*`.
Kill check (combined over both sessions, language-averaged target_rho, best FT arm = xlmr-large span multi): NN 0.696±0.009 vs floor 0.427 (gain +0.27); PV 0.713±0.032 vs floor 0.171 (ridge_char_target; gain +0.54). `KILL_VERDICT.txt` s1: `CONTINUE for nn,pv`; s2: `NO_DATA` (its only FT arm, xlmr-large, had 1 seed). **Verdict: CONTINUE for NN and PV.**
Failures: (a) all 30 mdeberta fine-tuning jobs failed at fold 0 within seconds with `ValueError: Attempting to unscale FP16 gradients` (the backbone parameters are fp16 when loaded under transformers 5.20.2; most likely the `dtype="auto"` default of v5 picks up the checkpoint dtype **[unverified]**; the smoke gate only fine-tunes xlmr-base so it did not catch this). That is why s2 took 1.15 h wall instead of about 5 h: only the frozen mdeberta job and the 5 xlmr-large seed-2024 jobs ran. Fix: load with `dtype=torch.float32` (or `.float()` the model) before building the optimizer, and smoke-test every backbone. (b) frozen+ridge crashed on PV for both models (`frozen.ridge_predict`: with a 1-column Y, Ridge returns 1-D predictions and `P[:, 0]` raises IndexError), so the frozen row has NN only.
Measured cost (sum of fold times, 1 GPU): xlmr-base about 0.49 GPU-h per (variant, seed) for all 5 scopes (estimate was 1.1); xlmr-large about 1.35-1.41 GPU-h per seed for 5 scopes (estimate 2.5). Session wall: s1 3.27 h (all jobs done, 11,774 s), s2 1.15 h (4,151 s); about 8.8 GPU-h allocated.
Why: a fine-tuned span-pooled encoder lifts target_rho by +0.27 (NN) to +0.54 (PV) over the char n-gram floors; span > cls by about 0.06; multilingual multi-task > per-language for every backbone and every set, most for DE PV (+0.055 on large); large > base by +0.054 avg4 (well over 1 SD). Context signal (within_rho) is real for PV (0.23-0.37) and small for NN (0.07-0.12), consistent with the C0 variance shares. Notably, frozen mdeberta + ridge on NN (0.699 avg) equals the best fine-tuned arm (0.696), so mdeberta fine-tuning, once fixed, may be the strongest base backbone.
Decision: continue to c2-r1. PD backbone = xlmr-large, multilingual scope (beats xlmr-base by more than 1 SD). Before c2-r1: fix the mdeberta fp16 bug and the frozen PV bug (CPU-testable), add a per-backbone 1-step fit to the smoke gate, and include mdeberta span multi (3 seeds, about 1 GPU-h) as a backbone check.
Needs user: Codabench metric/format check (STATUS.md open questions) before c2-r1; owner decisions in PAPER_PLAN.md section 9.

## C2 · 2026-12-03 · release c2-r1 (BUILT, not released) · stage `c2_r1`, 6 sessions on 2xT4
H (main, confirmatory H2, registered here BEFORE any C2 result): a prior + deviation head with set pooling over a target's contexts (`pd_pooled`, xlmr-large multilingual) beats plain span fine-tuning (`xlmr-large__span__multi`, C1 seeds 42/123/2024, same folds) on PV `within_rho` (language-averaged; paired bootstrap by target, 95% CI excludes 0) with no `target_rho` loss larger than 1 seed SD. The other arms fill the paradigm table and Tables 2-4 (exploratory unless listed as pre-registered in PROTOCOL.md).
Kill / decision rules (decided at ingest with `scripts/compare_runs.py`, C1 + C2 runs together):
- PD: promote `pd_pooled` to the final-candidate list only if H2 holds; else PD becomes a Table 2 row and the paper uses the fallback story (PAPER_PLAN section 2). If `pd_pooled` wins only because of pooling (`pd_pooled` > `pd_nopool` but `pd_nopool` <= plain), the gain is attributed to transductive set pooling and needs the rules answer (Needs user) before it can be submitted.
- QLoRA LLM: dropped from the final-candidate list (kept as a Table 1 row) if its avg4 `target_rho` is below `xlmr-large__span__multi` by more than 0.05 (PAPER_PLAN c3-r1 kill rule, applied post hoc on the 3 seeds).
- gbm rows, frozen rows, xling, nn_sep / nn_joint / pv_bimulti, span_len256: descriptive rows; none can become the submitted system unless it beats the best fine-tuned arm by the PROTOCOL selection rule.
- Noise: claims use max(seed SD over 5 seeds of `xlmr-large__span__multi`, |rerun1 s42 - C1 s42|).
Run: code `src/compartment/c2.py` (job lists, unit runner, smoke gate, report), `pd.py`, `llm.py`, `classical.py`, `compare.py`, `harness.py`; tests `tests/test_c2.py`, `tests/test_harness.py`. Same grouped 5-fold by target and seeds as C0/C1 (`fold_ids`; extra seeds 7, 99), fixed budgets (encoder: C1 `default_cfg`; LLM: `LLMCfg`), pooled-OOF scoring. Work unit = one (job, fold) (xling and frozen: one whole job), claimed dynamically by 2 GPU workers, seed-major.
Fixes from C1: (a) fine-tuned backbones are loaded in fp32 (`load_backbone_fp32`, `.float()` on any passed backbone) and `assert_fp32_trainable` runs before every optimizer (the mdeberta `Attempting to unscale FP16 gradients` failure); (b) frozen ridge returns (n, n_out) for PV (1-D Ridge output); (c) the smoke gate fits 2 optimizer steps for EVERY (kind, backbone, max_len) family of its session (mdeberta, xlmr-large plain/PD both modes/nn_sep both outputs/len256, all 4 frozen models with a PV ridge, Qwen2.5-7B 4-bit with peak memory and tok/s, LaBSE features + LightGBM); (d) heads are seeded explicitly (seed_all before building the model), no deterministic-algorithm flags.
Harness fix (BIG-ROUND brief, mandatory): SESSION_T0 on the first line of run_kaggle.sh; HARD_STOP = T0 + (9 - 1.25) h = 7.75 h; a unit starts only if 1.3 x its measured prior (max over successes AND failures of the same unit key, shared across workers; C1-measured defaults) fits before HARD_STOP; heartbeat line at every unit start/end with elapsed and remaining time; atomic `c2_r1_s<k>_partial.zip` (results + logs only; no data TSV, no weights, files > 25 MB skipped) after every unit and every 10 min from the wait loop; final `c2_r1_s<k>.zip` or `_FAILED.zip` removes the partial; main work under `timeout --signal=TERM --kill-after=300` until HARD_STOP + 30 min, TERM trapped (zips); workers and the CPU gbm process run under `setsid` and their process groups are killed at the end (wait loop stops at HARD_STOP + 20 min). Unit-tested in `tests/test_harness.py`.

Sessions -> arms (arm id = `<model>__<variant>__<scope kind>`; GPU-h = sum over units on 1 T4, from C1-measured fold times where available):
| session | arms (seeds) | units | GPU-h (central) | wall (2xT4, incl. ~0.4 h setup+smoke) | PAPER_PLAN rows |
|---|---|---|---|---|---|
| s1 | `frozen_xlmrb`, `frozen_mdeb`, `frozen_e5l` (multilingual-e5-large), `frozen_labse` (span-pooled last-4 + ridge, 4 sets, seeds 42/123/2024); `ft_mdeb_span` multi + per-language (42/123/2024) | 4 + 75 | 4.1 | 2.5 h | row 3 (frozen, now with PV), rows 5/6 + Table 4 (mdeberta) |
| s2 | `pd_pooled` (TRANSDUCTIVE), `pd_nopool`; xlmr-large multi (42/123/2024) | 30 | 5.0 | 3 h | row 8, Table 2 (+ post-hoc lam0 / lam05 / prior-oracle) |
| s3 | `nn_sep` (two models: modifier-only, head-only; EN+DE NN), `nn_joint` (one model, EN+DE NN), `pv_bimulti` (EN+DE PV); xlmr-large (42/123/2024) | 45 | 5.2 | 3 h | Table 3 (sharing) |
| s4 | `xling_en2de`, `xling_de2en` (train on all rows of one language, NN+PV; test on all rows of the other); xlmr-large (42/123/2024; seed = init only) | 6 | 0.7 | 0.8 h | Table 3 (transfer) |
| s5 | `qlora_qwen7b` (Qwen2.5-7B-Instruct nf4, LoRA r16 all linear, span-pooled regression heads, 1 epoch, batch 16, max_len 128, multi; 42/123/2024) on GPU; `gbm_lex`, `gbm_ctx` (LightGBM, 5 seeds 42/123/2024/7/99) on CPU | 15 + 40 | 6.3 (worst 11.3) | 3.7 h (worst 6.2) | row 7 (LLM), row 2 (classical_plus = `gbm_ctx`) |
| s6 | `xlmr-large__span__multi` seeds 7, 99 (-> 5 seeds with C1); same arm seed 42 `__rerun1`; `span_len256` (max_len 256; 42/123/2024) | 30 | 4.9 | 2.8 h | rows 6/9 (5 seeds), noise column; exploratory |
Total: about 26 GPU-h central (31 pessimistic), about 16 h of session wall over 6 sessions (32 allocated GPU-h at 2 GPUs per session). Ledger: C1 used about 8.8 GPU-h allocated; the 25 GPU-h envelope in gpu-ledger.md is exceeded: the BIG-ROUND brief (plentiful quota, about 16 accounts) authorises it; the owner should raise the envelope to about 45 GPU-h.
Notes: (1) `span_len256` is expected to be a null-effect control: the longest context is 376 characters (about 110 tokens), so max_len 128 already truncates almost nothing; the data has no wider context to add. (2) `pd_pooled` pools over all TEST contexts of a target at prediction time (unlabelled inputs only): whether the rules allow it is unverified. (3) xling numbers are pooled over all rows of the test language (no folds); they pair with the per-language and multilingual rows on the same targets. (4) The QLoRA LLM cost is unmeasured for this input length; the smoke gate prints the measured tok/s and peak memory, and the deadline guard stops starting folds that would not fit (seed-major, so complete seeds first).
Report (in-session `REPORT.md`/`report.json`, full at ingest): per arm and set, `target_rho`, `context_rho`, `within_rho` and `within_r_dev` (two readings of the context-variance correlation), RMSE, mean±SD over seeds, avg4; paired bootstrap by target (1000 resamples) for the in-session pairs and, at ingest, every arm vs `xlmr-large__span__multi`.
Result: pending
Needs user: (1) rules: is transductive use of a target's other TEST contexts (unlabelled) allowed? (decides whether `pd_pooled` may be submitted); (2) raise this task's GPU envelope (25 -> about 45 GPU-h); (3) release c2-r1 directly (each session smoke-gates itself, as C1 did) or a c2-r0 smoke round first.
