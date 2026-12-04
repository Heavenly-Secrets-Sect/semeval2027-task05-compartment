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

## C2 · 2026-12-03 · release c2-r1 (commit 4dd28dc; ingested 2026-12-04) · stage `c2_r1`, 6 sessions on 2xT4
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
Result (ingested 2026-12-04; release c2-r1 = commit 4dd28dc; zips fetched with `fetch-results.mjs 4dd28dc --every`; analysis `python -I scripts/compare_runs.py --runs <C1 s1,s2> <C2 s1..s6> --ref xlmr-large__span__multi --boot 1000`, output kept outside the repo; runs.csv rows `C2-*`). Grouped 5-fold by target, pooled OOF, target_rho (NN = mean of mod/head), mean±SD over seeds.
Run health: all 6 sessions `exit_code 0`, `failed: []`, `deadline skips: 0`, 0 failed units in timing; HF data download OK (`hf data files: [4 tsv]`), SMOKE OK in every session, no gated model. Wall: s1 1.54 h (5,557 s), s2 2.63 h (9,451 s; listed as kernel v2, the run is one complete session), s3 2.53 h, s4 0.29 h, s5 2.71 h, s6 2.45 h; total 12.1 h wall = 24.3 allocated GPU-h; unit-sum 23.5 GPU-h (s1 2.95, s2 5.10, s3 4.92, s4 0.52, s5 5.17 + 0.31 CPU-h, s6 4.80) vs 26 estimated. Completed vs planned: every planned arm x seed ran (s1 4 frozen x 3 seeds x 4 sets + 15 mdeberta FT jobs; s2 6 jobs; s3 9; s4 6; s5 3 LLM + 20 gbm jobs; s6 2 + 1 rerun + 3 len256). Privacy: zips hold only rows.csv (lang, task, context_id, target string), predictions (npy/npz), job/report json, logs; no .tsv, no context text, no gold ratings, no token string (grep for hf_/ghp_/KAGGLE_KEY/HF_TOKEN= empty).
Noise: rerun1 of seed 42 (s6) is bit-identical to C1 seed 42 (0.702/0.696/0.701/0.653 on both), so session noise = 0 and the claim threshold = 5-seed SD of the reference = 0.012.

target_rho | en-nn | de-nn | en-pv | de-pv | avg4 | ctx avg4 | within avg4 | rmse avg4 | GPU-h/seed
---|---|---|---|---|---|---|---|---|---
light floor (best per set) | 0.382 | 0.471 | 0.324 | 0.022 | 0.300 | - | 0 | - | 0
gbm_lex (5 seeds, CPU) | 0.489±0.016 | 0.539±0.014 | 0.433±0.019 | 0.184±0.039 | 0.411±0.012 | 0.331 | 0.000 | 0.937 | CPU
gbm_ctx (5 seeds, CPU) | 0.522±0.015 | 0.562±0.020 | 0.610±0.009 | 0.486±0.050 | 0.545±0.015 | 0.453 | 0.120 | 0.880 | CPU
frozen LaBSE + ridge | 0.581±0.010 | 0.574±0.011 | 0.636±0.027 | 0.519±0.035 | 0.577±0.005 | 0.464 | 0.154 | 0.890 | 0.06
frozen e5-large + ridge | 0.566±0.018 | 0.586±0.006 | 0.656±0.007 | 0.587±0.043 | 0.599±0.009 | 0.477 | 0.158 | 0.875 | 0.06
frozen xlmr-base + ridge | 0.644±0.011 | 0.603±0.003 | 0.663±0.029 | 0.611±0.015 | 0.630±0.008 | 0.511 | 0.168 | 0.848 | 0.06
frozen mdeberta + ridge | 0.704±0.009 | 0.689±0.002 | 0.795±0.001 | 0.655±0.010 | 0.711±0.004 | 0.563 | 0.193 | 0.812 | 0.06
QLoRA Qwen2.5-7B (3 seeds; UNDERFIT, see below) | 0.632±0.015 | 0.629±0.027 | 0.693±0.020 | 0.443±0.086 | 0.599±0.028 | 0.511 | 0.161 | 0.840 | 1.72
**ref** xlmr-large span multi (5 seeds 42/123/2024/7/99) | 0.695±0.010 | 0.707±0.017 | 0.726±0.020 | 0.695±0.028 | 0.706±0.012 | 0.594 | 0.195 | 0.795 | 0.82
xlmr-large span_len256 multi | 0.691±0.011 | 0.701±0.015 | 0.730±0.026 | 0.696±0.039 | 0.705±0.017 | 0.593 | 0.197 | 0.797 | 0.78
xlmr-large pd_pooled (TRANSDUCTIVE; 1 collapsed fold) | 0.687±0.065 | 0.685±0.070 | 0.722±0.033 | 0.669±0.049 | 0.691±0.048 | 0.596 | 0.178 | 0.799 | 0.85
xlmr-large pd_nopool | 0.711±0.018 | 0.728±0.008 | 0.744±0.017 | 0.713±0.018 | 0.724±0.008 | 0.608 | 0.195 | 0.787 | 0.85
mdeberta span per-lang | 0.743±0.006 | 0.746±0.005 | 0.805±0.002 | 0.681±0.025 | 0.744±0.005 | 0.598 | 0.190 | 0.793 | 0.37
**mdeberta span multi (NEW BEST)** | **0.757±0.012** | **0.767±0.007** | **0.796±0.009** | **0.726±0.029** | **0.762±0.006** | 0.622 | 0.195 | 0.775 | 0.37
Post hoc PD (compare.py): pd_nopool lam0 0.688 / lam05 0.717 / prior-oracle 0.989 (ctx 0.805 vs 0.783 for the gold-target-mean oracle); pd_pooled lam0 0.687 / lam05 0.690 / prior-oracle 0.997 (ctx 0.815).
Sharing / transfer (3 seeds, NN or PV sets only): nn_joint 0.692±0.023 / 0.709±0.007; nn_sep 0.688±0.013 / 0.711±0.012; pv_bimulti (EN+DE PV only) 0.727±0.009 / 0.650±0.027; zero-shot xling de2en: en-nn 0.411±0.032, en-pv 0.591±0.025; en2de: de-nn 0.535±0.019, de-pv 0.518±0.033.

Paired bootstrap by target vs the ref (A - ref, target_rho, 95% CI; en-nn / de-nn / en-pv / de-pv):
- mdeberta span multi: +0.062 [+0.041,+0.083] / +0.060 [+0.035,+0.088] / +0.070 [+0.022,+0.123] / +0.030 [-0.023,+0.083]; RMSE lower on NN (CI excludes 0).
- mdeberta span per-lang: +0.047* / +0.039* / +0.079* / -0.014 (ns). Frozen mdeberta: +0.009 / -0.017 / +0.069* / -0.041 (ns).
- pd_nopool: +0.016 [-0.002,+0.034] / +0.021 [+0.002,+0.039] / +0.019 [-0.014,+0.053] / +0.017 [-0.013,+0.053]; within_rho PV +0.009 / +0.017 (ns).
- pd_pooled: -0.008 / -0.022 / -0.004 / -0.026 (all ns); **within_rho PV -0.007 [-0.034,+0.021] / -0.027 [-0.061,+0.006]**. pd_pooled vs pd_nopool: -0.023* / -0.043* / -0.023 / -0.044* target_rho.
- span_len256: |diff| <= 0.005, all CIs include 0 (null control, as expected). nn_joint, nn_sep: |diff| <= 0.007, ns; nn_sep vs nn_joint ns. pv_bimulti: +0.001 (ns) / **-0.045 [-0.087,-0.003]** (DE PV needs the NN data).
- xlmr-large per-lang vs multi: DE PV -0.055 [-0.102,-0.012]; mdeberta multi vs per-lang: DE PV +0.044 [+0.009,+0.079] -> **H3 holds on both backbones**.
- QLoRA: -0.063* / -0.078* / -0.033 / -0.253*. gbm_ctx vs gbm_lex: +0.033* / +0.023* / +0.178* / +0.302* (context features matter for PV). xling vs in-language multi: -0.13 to -0.28, all CIs exclude 0, but all above the floors (zero-shot DE PV 0.518 vs floor 0.022).
Issues found (no session failed):
(a) pd_pooled seed 2024 fold 2 never trained: train_loss 1.12 -> 1.05 -> 1.02 over 3 epochs (healthy folds end at about 0.39), fold target_rho 0.019 (other folds 0.67-0.78), dev_sd 0.015 (others about 0.21); not flagged because `collapsed` only tests pred_sd < 0.02 (`src/compartment/pd.py:175`, same rule `encoder.py:242`) and pred_sd was 0.76 (noise). Our bug (no convergence check). Fix: mark a fold collapsed when the final-epoch train_loss > 0.8 (z-scored targets) or dev_sd < 0.05, and retry it once with init seed + 1000; report it. Without that fold, s2024 would sit near the other two seeds (0.705-0.721), so the pd_pooled vs pd_nopool gap is partly this artefact; the H2 test (PV within_rho) is negative on both PV sets regardless.
(b) QLoRA is underfit: train_loss at the end of the single epoch is 2.5-2.9 on z-scored targets (encoders: about 0.4; >1 means worse than the mean on the training data); step-100 loss 9-10. Likely the regression heads on raw Qwen last-layer span means (large norms) with lr_head 1e-3 (`src/compartment/llm.py:89-90`, `LLMCfg` line 25-26). Our bug (head scaling), not a resource issue (peak 5.4 GB, 285 tok/s). Fix: LayerNorm (or L2-normalise) the pooled features before the heads, zero-init the head bias at the train mean, lr_head 1e-4, 2 epochs; re-smoke with a loss < 1.0 assertion. The 0.599 row is therefore provisional, not a paradigm verdict.
(c) Benign warnings: `lr_scheduler.step() before optimizer.step()` (GradScaler skips the first fp16 step), sklearn feature-name warning in gbm.
Decisions (rules registered above):
- **H2 NOT supported**: pd_pooled does not raise PV within_rho (both CIs include 0, point estimates negative) -> PD is a Table 2 row; the paper uses the fallback story (paradigm comparison + variance decomposition). Transductive pooling gives no gain, so the rules question no longer blocks anything. pd_nopool (non-transductive) is +0.018 avg4 over plain span (> 0.012 noise; 1/4 per-set CIs excludes 0): exploratory positive, worth a test on the new best backbone.
- QLoRA: below the ref by 0.107 avg4 (> 0.05) -> dropped from the final-candidate list per the rule, but flagged underfit (b); a fixed rerun is optional (Table 1 row only).
- **New best arm: mdeberta span multi, 0.762±0.006 (3 seeds), +0.056 avg4 over the 5-seed ref (CI excludes 0 on 3/4 sets)**: becomes the final candidate and the new reference; it needs seeds 7/99 for the 5-seed rule.
- Descriptive rows done: frozen (mdeberta frozen ~ ref; LaBSE/e5 below xlmr-base), gbm, xling, nn_sep/nn_joint (no effect of sharing NN outputs), pv_bimulti (hurts DE PV), len256 (null).
Why: backbone matters more than any head: mdeberta-v3-base beats xlmr-large by +0.056 at under half the GPU cost, and even frozen mdeberta matches fine-tuned xlmr-large. The set-level prior did not help the within-target axis; the per-context prior+deviation decomposition (nopool) gives a small target_rho gain. The prior-oracle (gold target mean + predicted deviation) reaches ctx_rho 0.805-0.815 vs 0.783 for the gold mean alone, so the deviation heads carry some real context signal, mostly for PV.
Next (proposed c3-r1, 1 session 2xT4, about 3.5 GPU-h, about 2 h wall): mdeberta span multi seeds 7/99 + rerun s42 (1.1 GPU-h); mdeberta pd_nopool multi 42/123/2024 (about 1.2 GPU-h); re-run pd_pooled xlmr-large s2024 fold 2 with the collapse fix (0.17 GPU-h); optional fixed QLoRA seed 42 (about 1.7 GPU-h, fold 0 kill rule). Needs the builder fixes (a) and (b) first.
Needs user: (1) rules: is transductive use of a target's other TEST contexts (unlabelled) allowed? (decides whether `pd_pooled` may be submitted); (2) raise this task's GPU envelope (25 -> about 45 GPU-h); (3) release c2-r1 directly (each session smoke-gates itself, as C1 did) or a c2-r0 smoke round first.
Needs user (after ingest 2026-12-04): (1) is now moot for submission (pd_pooled lost); (2) ledger: C1 8.8 + C2 24.3 allocated = about 33 GPU-h used; (3) done (released directly). New: go for c3-r1 (about 3.5 GPU-h) once the builder lands fixes (a) and (b); Codabench metric/format check still open.
