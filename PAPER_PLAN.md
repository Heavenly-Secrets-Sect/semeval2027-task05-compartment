# PAPER_PLAN: semeval2027-task05-compartment (system description paper)

Written 2026-12-03, before C1 results. This is the research design, fixed in advance: changes after results go in the change log at the bottom. **[U]** = unverified (official metric, format and dates were not readable on 2026-12-03: the task site points to Codabench 17971, whose pages need a login/JS).

## 1. Task in one paragraph
Input: a target expression in one sentence of context: an English or German noun compound (modifier + head) or particle verb (base + particle). The context does not mark the target. Output: in-context compositionality ratings on a 0-5 scale (mean of human ordinal ratings). NN gives two ratings (contribution of the modifier and of the head), PV gives one. Data: EN NN 444 targets / 3,480 contexts, DE NN 461 / 3,298, EN PV 158 / 1,557, DE PV 158 / 1,490 (about 7-10 contexts per target). The split is by target, so test targets are unseen **[U: 80/20]**. Metrics **[U]**: Spearman rho (main), context-variance correlation, RMSE. It is not confirmed whether Spearman is computed over contexts or over target means, so we report target-level rho (`target_rho`, our protocol's primary), context-level rho (`context_rho`), two readings of the variance metric (`within_rho`, `within_r_dev`) and RMSE (PROTOCOL.md). We enter all four sets: Subtask A (NN) and Subtask B (PV), in EN and DE.

## 2. Paper type and working title
- **Primary: PARADIGM COMPARISON, with one proposed component on the best paradigm (hybrid).** All paradigms run on the same grouped-by-target folds and seeds: (i) classical lexical/distributional features, (ii) a frozen encoder with ridge, (iii) a fine-tuned encoder with span pooling, (iv) optionally a QLoRA LLM with a regression head. The proposed component is the **prior + deviation (PD) head**, described below.
- Why: half the comparison rows already exist or are running (C0 floors, C1 frozen/CLS/span, per-language/multilingual), so the comparison costs little more. The C0 finding (target identity explains 52-88% of the variance; context matters mainly for PV) tells us what to propose. The task is training-heavy and encoder-friendly, which suits the owner.
- **PD idea:** at test time the system sees all ~10 contexts of an unseen target at once. One head predicts the target-level prior from a representation pooled over all of the target's contexts. A second head predicts each context's deviation from that prior. Prediction = prior + lambda * deviation. This matches the two official axes: overall Spearman, and context variance.
- **Fallback (PD does not beat the plain fine-tuned encoder by more than 1 SD):** a paradigm comparison plus a variance-decomposition analysis: "how much of in-context compositionality is lexical prior, and which paradigm captures the context part". The negative PD result becomes an analysis finding (for NN, within-target variance is mostly annotator noise).
- Working title: *"<Team> at SemEval-2027 Task 5: Target Prior plus Context Deviation for In-Context Compositionality of Compounds and Particle Verbs"*. Fallback title: *"... : Lexical Priors versus Context, a Paradigm Comparison for In-Context Compositionality"*.

## 3. Research questions, hypotheses, contributions
- **RQ1 (paradigms):** Under unseen-target evaluation, how do the paradigms rank on Spearman / variance correlation / RMSE per language and per construction (classical, frozen, fine-tuned span-pooled, LoRA-LLM)? Which one is worth its GPU cost? -> Table 1 + cost column.
  - H1 (confirmatory): the fine-tuned span-pooled encoder beats the best light floor on language-averaged `target_rho` by more than 1 seed SD, for NN and for PV. This is the C1 kill criterion.
- **RQ2 (prior vs context):** Does separating a set-aggregated target prior from a per-context deviation improve both axes, mainly for PV, where within-target variance exceeds the noise estimate?
  - H2 (confirmatory): PD > plain span-FT on PV `within_rho` (paired bootstrap over targets, CI excludes 0), with no `target_rho` loss larger than 1 SD. For NN we expect the deviation weight lambda to shrink to about 0 (exploratory).
  -> Table 2 (ablation).
- **RQ3 (cross-lingual and multi-task sharing):** Does a multilingual multi-task model (EN+DE, NN+PV, joint modifier/head) beat per-language models, especially for the hardest set (DE PV, floor 0.02)? How much transfers zero-shot EN<->DE?
  - H3 (confirmatory): multilingual >= per-language on DE PV `target_rho`. The other comparisons are exploratory.
  -> Table 3.
- Contributions:
  - A controlled paradigm comparison on unseen targets, with grouped CV, 3-5 seeds and paired tests, including the GPU cost of each paradigm.
  - The PD head: a set-aggregated prior plus a context deviation, with a single interpretable lambda per construction.
  - A variance-decomposition analysis: between- vs within-target variance, compared with the noise ceiling, per language and construction. This shows where context modelling can and cannot pay off.
  - Cross-lingual / multi-task transfer results for compositionality in EN and DE.

## 4. Related work positioning
- Miletic & Schulte im Walde, TACL 2024 survey on MWE semantics in transformers ([2024.tacl-1.33](https://aclanthology.org/2024.tacl-1.33.pdf)). It frames compositionality as context-dependent. We reuse the framing and test it empirically per construction.
- Miletic & Schulte im Walde, ACL 2025, *Modeling the Evolution of English Noun Compounds with Feature-Rich Diachronic Compositionality Prediction* ([2025.acl-long.984](https://aclanthology.org/2025.acl-long.984)). It uses feature-rich (distributional/cosine) predictors and reports that compositionality needs little contextualisation. We reuse the feature family in our classical row. The fact that context barely matters for NN is consistent with our C0 variance shares, and we test it per construction.
- Jenkins, Miletic & Schulte im Walde, Findings ACL 2025, *Multi-word Measures* ([2025.findings-acl.566](https://preview.aclanthology.org/display_plenaries/2025.findings-acl.566.pdf)), and *Probing BERT for German Compound Semantics* ([arXiv 2505.14130](https://arxiv.org/abs/2505.14130)). We reuse their layer-wise / span-pooled encoder representations (they motivate our frozen and span rows).
- SemEval-2022 Task 2 (idiomaticity, [arXiv 2204.10050](https://arxiv.org/abs/2204.10050)) and AdMIRe 2025 ([arXiv 2503.15358](https://arxiv.org/abs/2503.15358)): prior MWE shared tasks. Fine-tuned multilingual encoders were strong there, and we reuse that recipe as our main encoder paradigm. What is new here: graded ratings, a split by target, and particle verbs.
- New in our paper: the PD head (set-level prior + context deviation, transductive over a target's test contexts), and the paradigm comparison including the cost of each paradigm. **[U]** whether the task paper reports organiser baselines.

## 5. MAIN RESULTS TABLE (Table 1)
Protocol (PROTOCOL.md v1): grouped 5-fold by target, pooled out-of-fold predictions, seeds 42/123/2024 (5 seeds for the final candidates), fixed training budget. Significance: paired bootstrap over targets against the row "best fine-tuned encoder", on the same folds. Session-to-session noise: one rerun of the best arm in a separate session (see section 8). The official test score is added as one extra column at the end; no other leaderboard use.

Columns: `target_rho` for en-nn | de-nn | en-pv | de-pv | avg, plus avg `context_rho`, avg `within_rho`, avg RMSE, and GPU-h (train, all 4 sets, 1 seed). The NN value is the mean of the modifier and head outputs. The per-output (mod/head) split and per-set `context_rho`/`within_rho`/RMSE go to the appendix table.

| # | System (paradigm) | Status |
|---|---|---|
| 0a | Constant (train mean) / organiser baseline **[U]** | DONE C0 (rho 0; RMSE 0.945/0.930/1.091/1.072). Organiser baseline TODO when published |
| 0b | Oracle target mean (upper bound, grey row; uses gold) | DONE C0 (target rho 1.0; ctx 0.781/0.849/0.702/0.798) |
| 1 | Classical: char 2-5-gram ridge on the part strings (best of parts/target) | DONE C0: 0.382±0.019 / 0.471±0.009 / 0.324±0.033 / 0.022±0.036 (DE PV = target-string ridge) |
| 2 | Classical+: char n-grams + distributional features + LightGBM. Built as `gbm_ctx` (char 2-5-gram SVD, lengths, wordfreq Zipf, LaBSE type-level cosines target/part1/part2 and in-context span cosines) and the context-free ablation `gbm_lex`; fastText replaced by frozen LaBSE vectors (7 GB fastText bins per language avoided) | DONE c2-r1 s5 (5 seeds, CPU): gbm_ctx 0.522±0.015 / 0.562±0.020 / 0.610±0.009 / 0.486±0.050, avg4 0.545±0.015; gbm_lex avg4 0.411±0.012 (ctx > lex on all sets, CI excludes 0) |
| 3 | Frozen encoder + ridge (last-4-layer mean, span-pooled; xlmr-base and mdeberta, best shown) | PARTIAL c1-night-001: NN DONE (mdeberta 0.704±0.008 / 0.695±0.006; xlmr-base 0.644 / 0.603); PV crashed (1-D bug, fixed) -> DONE c2-r1 s1 (3 seeds, all 4 sets): mdeberta 0.704 / 0.689 / 0.795 / 0.655, avg4 0.711±0.004 (best); xlmr-base 0.630, e5-large 0.599, LaBSE 0.577 |
| 4 | Fine-tuned encoder, CLS ("target [SEP] context"), best backbone | DONE c1-night-001 (xlmr-base multi: 0.596 / 0.595 / 0.664 / 0.516, avg4 0.593±0.002); mdeberta cls failed (fp16 bug), not needed for the table; **mdeberta cls (5 seeds) + xlmr-large cls (3 seeds) BUILT c4-r1 s4/s6** |
| 5 | Fine-tuned encoder, span pooling, per-language (xlmr-base / mdeberta / xlmr-large, best as main row, others in the appendix) | DONE c1-night-001 for xlmr-large (0.676 / 0.668 / 0.698 / 0.641, avg4 0.671±0.014, 3 seeds) and xlmr-base (avg4 0.619±0.011); mdeberta DONE c2-r1 s1 + c3-r1 s1 (5 seeds): per-language 0.746 / 0.746 / 0.801 / 0.689, avg4 0.746±0.005; xlmr-large per-lang 5 seeds 0.665±0.013, xlmr-base 0.617±0.009 (c3-r1 s3) |
| 6 | Fine-tuned span, multilingual multi-task (one encoder, 4 sets) | DONE, 5 seeds (c3-r1 s1): **mdeberta 0.758 / 0.767 / 0.804 / 0.733, avg4 0.766±0.007** (rerun s42 bit-identical); xlmr-base 5 seeds 0.650±0.003. Earlier: **mdeberta (c2-r1 s1) 0.757 / 0.767 / 0.796 / 0.726, avg4 0.762±0.006 (3 seeds; NEW BEST, +0.056 vs xlmr-large, CI excludes 0 on 3/4 sets)**; xlmr-large now 5 seeds (C1 + c2-r1 s6) 0.695 / 0.707 / 0.726 / 0.695, avg4 0.706±0.012; xlmr-base avg4 0.651±0.002 |
| 7 | QLoRA LLM regression head (Qwen2.5-7B-Instruct 4-bit, span-pooled last hidden layer, multilingual scope, 3 seeds) | DONE c2-r1 s5 but UNDERFIT (train loss 2.5-2.9 on z-scored targets; head-scaling bug): 0.632 / 0.629 / 0.693 / 0.443, avg4 0.599±0.028 -> dropped from final candidates (rule: < ref - 0.05); fixed head DONE c3-r1 s4-s6 (3 seeds each, exploratory; train loss 0.29-0.49): qlora_qwen7b_ln 0.678 / 0.692 / 0.779 / 0.595, avg4 0.686±0.014; qlora_llama8b_ln 0.685 / 0.684 / 0.749 / 0.573, avg4 0.673±0.016; GPU-h 3.3/seed. Kill rule fired (< ref - 0.05): Table 1 rows only. **Frozen-LLM + ridge row BUILT c4-r1 s6** (Qwen2.5-7B and Llama-3.1-8B 4-bit, span-pooled mean of the last 4 hidden states, ridge, 3 fold seeds; the cheap LLM point for Fig. 2) |
| 8 | **Proposed: span-FT + PD head** (set-aggregated prior + deviation, lambda tuned in inner CV) | DONE c2-r1 s2 (xlmr-large, 3 seeds): pd_pooled avg4 0.691±0.048 (one collapsed fold, s2024 f2), pd_nopool 0.724±0.008 (+0.018 vs plain, exploratory). **H2 NOT supported** (PV within_rho -0.007 / -0.027, CIs include 0) -> fallback story; pd_pooled s2024 fold merged (c3-r1 s1): pd_pooled 0.719±0.007, H2 still not supported. DONE c3-r1 (5 seeds): mdeberta pd_nopool 0.752±0.003 (-0.014 vs plain, ns); **`mdeb_compdist` (pre-registered) 0.760±0.007, NOT supported** (-0.006, all CIs include 0). **mdeberta pd_pooled BUILT c4-r1 s1 (5 seeds)** |
| 9 | Final submitted system: seed-average ensemble of the best of rows 5/6/8 (+ row 2 if it helps on CV) | CV DONE c3-r1: **pre-registered OOF ensemble `ens_mdeb_xlmrl` (mdeberta + xlmr-large span multi) 0.762 / 0.776 / 0.805 / 0.752, avg4 0.774±0.010 (5 seeds), SUPPORTED narrowly** (+0.008 > 1 SD; CI excludes 0 on DE NN, DE PV (lo +0.0003)) -> final candidate; 3-member (+xlmr-base) 0.773 (tie, not chosen); plain mean 0.769. **8-seed confirmation BUILT c4-r1 s1 + s2 (pre-registered H4: mdeberta and xlmr-large span multi seeds 314/555/1234; if H4 fails the final system reverts to mdeberta alone)**; `ens_mdeb_xlmrl_gbm` (+ gbm_ctx, seeds 314/555/1234 BUILT c4-r1 s2) at the c4 ingest (`scripts/ensemble_oof.py`); final retrain on all targets TODO (January) |

Counts (after the C3 ingest 2026-12-06): DONE 10 (0a, 0b, 1-8; 7 = exploratory, kill rule fired), PARTIAL 1 (9: CV done, 8-seed confirmation and final retrain TODO). Organiser baseline in 0a still TODO. c4-r1 BUILT 2026-12-06 (not released): extra rows for 4, 6 (8 seeds), 7 (frozen LLM), 8 (mdeberta pd_pooled), 9 (H4 + gbm member), Tables 2-4, Fig. 2.

## 6. Ablation and analysis tables / figures
| Item | RQ | Content | Status |
|---|---|---|---|
| Table 2: PD ablation (PV and NN, language-averaged `target_rho` + `within_rho`) | RQ2 | plain span-FT (row 5) / `pd_full` / `pd_noagg` (prior from single-context pooling, no set aggregation) / lambda = 0 (prior only) / lambda = 1 (no shrinkage) / prior oracle (gold target mean + predicted deviation: upper bound of the deviation head) | DONE c2-r1 s2: plain 0.706 / pd_pooled 0.691 / pd_nopool 0.724 / lam0 0.687 (pooled), 0.688 (nopool) / lam05 0.690 / 0.717 / prior oracle 0.997 / 0.989 (ctx 0.815 / 0.805 vs 0.783 gold mean); pd_pooled s2024 f2 redo DONE c3-r1 s1 (merged: pd_pooled 0.719±0.007, H2 unchanged); mdeberta rows DONE c3-r1 (5 seeds): plain 0.766 / pd_nopool 0.752 / lam0 0.721 / lam05 0.744 / prior oracle 0.986 / compdist 0.760 (all ns vs plain); **BUILT c4-r1: mdeberta pd_pooled 5 seeds (s1); context ablation `mdeb_span_noctx` 8 seeds (s4, pre-registered H5: context > target string only on PV target_rho and within_rho)** |
| Table 3: sharing / transfer (DE PV, EN PV, DE NN, EN NN) | RQ3 | per-language vs multilingual (C1) / multilingual without joint mod+head (separate heads per output) / zero-shot EN->DE and DE->EN (`xling_en2de`, `xling_de2en`) | per-lang vs multi DONE c1-night-001 (paired test at the C2 ingest); DONE c2-r1: multi > per-lang on DE PV for xlmr-large (+0.055) and mdeberta (+0.044), CIs exclude 0 (H3 holds); nn_joint / nn_sep = ref (ns); pv_bimulti DE PV -0.045 (sig); xling de2en EN NN 0.411 / EN PV 0.591, en2de DE NN 0.535 / DE PV 0.518; 5-seed re-check DONE c3-r1: multi > per-lang on 12/12 (set, backbone) for mdeberta / xlmr-large / xlmr-base, CI excludes 0 on 10/12; DE PV -0.044* / -0.052* / -0.027 (H3 holds); **BUILT c4-r1 s3: mdeberta nn_sep / nn_joint / pv_bimulti / xling_en2de / xling_de2en, 5 seeds; mdeberta per-language seeds 314/555/1234 (s1) -> H3 on 8 seeds** |
| Table 4 (appendix): backbone and pooling | RQ1 | xlmr-base / mdeberta / xlmr-large x span / cls, all metrics per set | DONE for xlmr-base (span, cls) and xlmr-large (span); mdeberta span DONE c2-r1 s1 (best backbone); `span_len256` DONE c2-r1 s6: 0.705±0.017, null (|diff| <= 0.005); **BUILT c4-r1: mdeberta cls 5 seeds (s4), FT e5-large and FT LaBSE span multi 3 seeds (s5), xlmr-large cls 3 seeds (s6)** |
| Fig. 1: variance decomposition | RQ2 | between-target vs within-target share per set, the noise-ceiling band (from mean annotator SD, rater count **[U]**), and the `within_rho` reached by the best system | data DONE C0; system points available from c2-r1 (within avg4 0.195 best); figure TODO (CPU) |
| Fig. 2: paradigm cost vs score | RQ1 | GPU-h (log scale) vs avg `target_rho`, one point per row of Table 1 | data DONE (GPU-h per seed: frozen 0.06, mdeberta 0.37, compdist 0.64, xlmr-large 0.82, PD 0.48-0.85, ensemble 1.19, QLoRA-ln 3.3, gbm CPU); figure TODO (CPU, c4-r1 ingest; frozen-LLM points BUILT c4-r1 s6) |
| Error analysis (half a column) | RQ1/RQ2 | residuals by target frequency, by rating range (PV mid-range vs NN skewed high), by span-finding failure (CLS fallback 0-4%), plus DE separable-verb contexts | TODO after c2-r1, CPU |

## 7. Trial / practice submission
- Platform: Codabench 17971, practice phase until 9 Jan **[U]**; trial data are EN only, for a format check **[U]**. Daily/total limits **[U]**: read them before the first upload.
- **Now (no GPU):** the owner downloads the trial files and checks the format (file names `[lang]-[task]-pred.tsv`, columns `ContextID, ModAvg, HeadAvg` / `ContextID, Avg` are our ASSUMPTION in `compartment.data.write_pred_tsv`). Submit the C0 char-ngram ridge floor (row 1) on the trial set purely to validate the format. The predictions are generated on Kaggle CPU, not on the Mac.
- **After the c1-night-001 ingest:** submit the best C1 arm once to the practice phase, as a pipeline check only. Its score is never used for selection (PROTOCOL).
- The final system follows the PROTOCOL final-submission rule (best mean CV `target_rho`, ties to the cheaper system, seed-averaged, retrained on all targets).

## 8. Remaining experiment plan
GPU-h so far: c1-night-001 is about 15-18 GPU-h (s1 running up to the 7.5 h budget on 2 GPUs; s2 finished in 1.33 h wall). The task envelope is 25 GPU-h (ledger), so about 7-10 GPU-h remain. The plan below needs about 22-26 GPU-h more: **owner decision 2**.

**c1-night-001 ingest (0 GPU-h, now).**
- s2 ran 1.33 h vs about 5 h estimated. Check whether the mdeberta jobs were skipped (fast tokenizer) or failed per job before trusting row 3/4/5 mdeberta numbers.
- Read `KILL_VERDICT.txt`. KILL (fine-tuning not > floor + 1 SD for both NN and PV) -> REUSE-style fallback paper: floors + frozen + classical_plus + variance analysis. Skip c2-r1's PD arms; run only `classical_plus` + `xling`.
- Pick the PD backbone: xlmr-large if it beats xlmr-base by more than 1 SD on avg `target_rho`, otherwise the best base model (cheaper; more seeds fit).

**c2-r1 (2 sessions x 2xT4, about 12-14 GPU-h).** Fills rows 2 and 8 and Tables 2-3. All arms use 3 seeds and the C0/C1 folds.
- s1: `pd_full`, `pd_noagg` on the chosen backbone, per-language scope (4 sets). PD details: the prior head reads the mean of the span vectors of all contexts of the target in the batch (target-grouped batches, all contexts of a target together). The loss is MSE(target mean) + MSE(centred deviation). Estimate about 5-7 GPU-h on base.
- s2: `pd_full` multilingual scope; `mtl_sep_heads` (NN, multilingual, separate mod/head heads); `xling_en2de`, `xling_de2en` (train on one language's NN+PV, predict the other; 1 model per seed, no folds needed beyond the target split of the evaluation language); `classical_plus` on CPU at the start of the session (fastText cc.en/cc.de, LightGBM). Estimate about 6-7 GPU-h.
- Variant budget: PROTOCOL counts 6/8 after C1. `pd_full` + `classical_plus` = 8. `pd_noagg`, `mtl_sep_heads` and the `xling` runs are ablations of registered arms, not selection candidates. Log this in the PROTOCOL change log **before** the release, together with H1-H3 as the confirmatory hypotheses.
- Kill/decision: PD promoted if H2 holds (PV `within_rho` up, CI excludes 0, `target_rho` not down by more than 1 SD). If PD fails on PV -> fallback story; PD becomes one row in Table 2. `classical_plus` stays in Table 1 regardless.

**c2-r2 (1 session, about 6-8 GPU-h).** Confirmatory and noise run.
- Seeds 7 and 99 for the final candidate (PD or plain span-FT) and its reference row 5, giving 5 seeds both.
- Plus one **rerun of seed 42 of the best arm** on a different Kaggle session/account, to measure session-to-session noise (Task 10 saw 0.05 vs 0.007 seed noise). Claims use the pooled SD (max of seed SD, session SD).
- Fills row 9 (CV) and the significance column.

**c3-r1 (conditional, 1-2 sessions, about 8-10 GPU-h): `qlora_qwen7b`.** Row 7.
- Only if the owner wants the LLM paradigm and the budget allows.
- Kill: drop it from the table (one line in the text) if fold 1 of seed 42 is below row 5 by more than 0.05 avg `target_rho`.
- fp16 on T4, 4-bit, r=16, max_len 160, multilingual scope.

**c3-r2 (January, about 3 GPU-h).** Final retrain of the chosen system on all training targets (seed-averaged), then predict the test set when it is released (10 Jan **[U]**; the task site's date list is ambiguous). Submit inside the evaluation window (by 31 Jan **[U]**).

## 9. Risks, fallback, owner decisions
Risks:
1. **Metric reading [U]:** if the official Spearman is context-level, NN scores are dominated by the target prior, so the PD advantage, which lives in the within-target part, may not show on the leaderboard. Mitigation: report all metric readings, and register H2 on `within_rho`, which matches the official variance metric.
2. **Small PV data** (158 targets per language): SDs of about 0.03-0.06. Mitigation: 5 seeds, the session rerun, and the paired bootstrap over targets.
3. **Budget overrun** (section 8): c3-r1 is the first thing cut.
4. **Format / rules [U]** not yet read.
5. **c1-night-001 s2 anomaly** (short run): it may cost a mdeberta rerun (about 5 GPU-h). If mdeberta failed, the backbone table is xlmr-only, which is acceptable.

Fallback story: a paradigm comparison plus variance analysis ("lexical prior dominates; context helps only for PV"). This needs only rows 0-6 and Fig. 1, which are DONE or RUNNING once C1 is ingested.

The 3 owner decisions:
1. Include the QLoRA-LLM paradigm (c3-r1, about 8-10 GPU-h) or keep the paper encoder-only?
2. Raise this task's envelope from 25 to about 40 GPU-h, or cut c2-r1 s2 (cross-lingual + multilingual PD)?
3. Read on Codabench and confirm the metric definitions (context- vs target-level Spearman; what the variance correlation is), the submission format, and the dates. The primary metric in PROTOCOL depends on this, and it must be logged before c2-r1.

## 10. Paper skeleton (5 pages + references)
- **Introduction (0.6 p):** in-context compositionality is part lexical prior and part context. We split the two, compare four paradigms on unseen targets, and give the rank/standing.
- **Background (0.4 p):** the task, data and metrics; related MWE shared tasks and compositionality work.
- **System (1.0 p):** span finding (heuristic, 96-100% coverage); classical features; frozen and fine-tuned span-pooled encoders; multilingual multi-task heads; the PD head (with a figure); optionally the LoRA-LLM head.
- **Experimental setup (0.5 p):** grouped 5-fold by target, seeds, fixed budgets, metric readings, bootstrap test, compute.
- **Results (1.0 p):** Table 1 (paradigms), official test score; Fig. 2 (cost vs score).
- **Analysis (1.0 p):** Table 2 (PD ablation), Table 3 (cross-lingual / sharing), Fig. 1 (variance decomposition vs noise ceiling), error analysis.
- **Conclusion (0.2 p):** which paradigm to use, and when context pays off (PV, not NN).
- **Limitations (unnumbered, about 0.3 p):** heuristic spans; metric ambiguity; small PV data; transductive use of a target's test contexts; no diachronic analysis (period hidden).

## Change log
| Date | Change | Why | Results seen? |
|---|---|---|---|
| 2026-12-03 | v1 written | paper planning before C1 ingest | C0 floors only; C1 not ingested |
| 2026-12-03 | Table status updated after the C1 ingest; PD backbone fixed to xlmr-large multilingual (beats xlmr-base by more than 1 SD) | c1-night-001 results | yes, C1 |
| 2026-12-03 | c2-r1 BUILT (6 sessions): rows 2, 3 (PV), 5/6 (mdeberta), 7 (LLM, moved forward), 8 (PD), 9 (5 seeds + rerun), Tables 2-4 marked BUILT; arm ids pd_full -> `pd_pooled`, pd_noagg -> `pd_nopool`, mtl_sep_heads -> `nn_sep`, classical_plus -> `gbm_ctx` (never run under the old ids); fastText replaced by frozen LaBSE features | BIG-ROUND brief | C1 only |
| 2026-12-04 | C2 ingested: rows 2, 3, 5, 6, 7, 8 and Tables 2-4 DONE; H2 not supported -> fallback story (paradigm comparison + variance decomposition) is primary; final candidate switched to mdeberta span multi | c2-r1 results | yes, C1 + C2 |
| 2026-12-04 | c3-r1 BUILT (7 sessions): rows 6/9 (mdeberta 5 seeds + rerun, ensemble), 7 (fixed QLoRA Qwen + Llama), 8 (pd_nopool mdeberta, fold redo), new compdist row, Table 3 per-lang vs multi with 5 seeds for xlmr-large / mdeberta / xlmr-base; mdeberta-v3-large skipped (no multilingual large checkpoint exists) | BIG-ROUND + HARDENING briefs, orchestrator requests | C1 + C2 |
| 2026-12-06 | C3 ingested: rows 5-9 and Tables 2-4 updated; `ens_mdeb_xlmrl` (pre-registered) supported narrowly -> final candidate; `mdeb_compdist` not supported; QLoRA kill rule fired; c4-r1 proposed (8-seed ensemble confirmation, mdeberta pd_pooled / Table 3 arms / context ablation, cls + e5-large + LaBSE FT backbones, frozen-LLM row) | c3-r1 results | yes, C1 + C2 + C3 |
| 2026-12-06 | c4-r1 BUILT (6 sessions; PROTOCOL change log first: variant budget 32 -> 40, H4 + H5 registered before any C4 result): rows 4 (mdeberta 5 seeds + xlmr-large cls), 6/9 (H4: 8 seeds for both ensemble members), 7 (frozen Qwen/Llama + ridge), 8 (mdeberta pd_pooled), 9 (+ gbm_ctx member, gbm seeds 314/555/1234), Table 2 (noctx ablation = H5, 8 seeds), Table 3 (mdeberta nn_sep / nn_joint / pv_bimulti / xling 5 seeds; per-language 8 seeds for H3), Table 4 (FT e5-large, FT LaBSE) | owner: as many useful experiments as possible within <= 8.5 h per session | C1 + C2 + C3 |
