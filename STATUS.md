# STATUS: semeval2027-task05-compartment
Last updated: 2026-12-04 (c2-r1 ingested). Update this file at the end of every working session. Research details: RESEARCH.md. Items marked **[unverified]** were not confirmed from the task page or the data files.

## Task
- SemEval-2027 Task 5: ComPartMENT: https://sites.google.com/view/semeval-compartment
- Platform: Codabench 17971 (no approval needed; practice phase open until 9 Jan **[unverified]**, trial data EN only for format check)
- Data (CONFIRMED from the files, `data/files/train/`, gitignored): EN NN 3,480 rows / 444 targets, EN PV 1,557 / 158, DE NN 3,298 / 461, DE PV 1,490 / 158. Test: 10 Jan 2027 **[unverified]**; split 80/20 BY TARGET with unseen test targets **[unverified]**.
- Metric **[unverified]**: Spearman rho (main), context-variance correlation, RMSE; ratings 0-5 (the files confirm the 0-5 range). Exact definitions (target-level or context-level, how the variance correlation is computed) not read; see PROTOCOL.md.
- Rules **[unverified]**: one team per person; external resources and pretrained models allowed if documented; published compositionality ratings of the targets are forbidden; commercial LLM APIs discouraged. Submission = zip of [lang]-[task]-pred.tsv files **[unverified: no format file in repo/data; column layout assumed, see PROTOCOL.md]**.
- Dates: Evaluation 10-31 Jan 2027 **[unverified]**.

## Data facts (computed locally in seconds: `python -I scripts/eda.py`; table in cycles.md C0)
- Columns as documented. Context text does NOT mark the target; surface forms are inflected/separated, so `compartment.spans.find_spans` locates them heuristically (found: EN NN 98.6%, DE NN 97.8%, EN PV 100% (particle at least), DE PV 95.8%; the rest fall back to [CLS]).
- Between-target share of rating variance: EN NN mod 0.74 / head 0.68, DE NN mod 0.77 / head 0.88, EN PV 0.52, DE PV 0.64. So a target-only oracle already gets context-level Spearman 0.70-0.85, and context matters most for particle verbs (36-48% of variance is within target). If about 10 raters per context (**[unverified]**) annotator noise alone explains about 85-100% of within-target variance for NN but only 44-58% for PV: within-target modelling is promising for PV, probably noise for NN.
- Duplicate contexts: EN NN 4 texts shared by two targets, EN PV 1, DE 0; no duplicate (target, text) pair. HTML entities: only DE PV (188 rows: `&quot;` 393 occurrences, `&apos;` 24, `&amp;` 2); the loader unescapes them. EN contexts have `""` quote artefacts (417 NN rows, 296 PV rows) left as is.
- Targets with <5 contexts: EN NN 4 targets (1, 3, 3, 4 contexts), EN PV 5 targets (<10 but >=5). Rating distribution is skewed high for NN (mean 3.7/3.9 EN, 4.3/3.6 DE) and mid-range for PV (2.5/2.6).

## Current state
- Phase: Khoi dong -> Lap. C0 done (light floors). C1 (`c1-night-001`, commit cbd1e78) RAN and is ingested 2026-12-03: **CONTINUE for NN and PV**.
- C1 best arm: xlmr-large span-pooled, multilingual multi-task: target_rho EN NN 0.691±0.011, DE NN 0.701±0.015, EN PV 0.730±0.026, DE PV 0.696±0.039 (avg4 0.705±0.017, 3 seeds) vs floors 0.382/0.471/0.324/0.022. Span > cls (~+0.06), multi > per-language everywhere, large > base (+0.054 avg4). within_rho: PV 0.23-0.37, NN 0.07-0.12. Frozen mdeberta + ridge on NN = 0.699 avg (as good as the best FT arm). Details: cycles.md C1.
- **C2 (`c2-r1`, commit 4dd28dc) RAN and is ingested 2026-12-04** (all 6 sessions exit 0, no failed unit, 24.3 allocated GPU-h; cycles.md C2). **New best: mdeberta-v3-base span multilingual, avg4 target_rho 0.762±0.006 (3 seeds)**, +0.056 over xlmr-large span multi (now 5 seeds: 0.706±0.012; CI excludes 0 on EN NN, DE NN, EN PV). Rerun of seed 42 is bit-identical to C1 (session noise 0). **H2 (pd_pooled raises PV within_rho) NOT supported** -> fallback story; pd_nopool +0.018 (exploratory). H3 (multi >= per-lang on DE PV) holds on both backbones. QLoRA Qwen-7B 0.599 (dropped; underfit, train loss 2.5-2.9). gbm_ctx 0.545, frozen mdeberta 0.711, xling zero-shot 0.41-0.59, len256 null.
- C2 issues for the builder: (a) pd_pooled s2024 fold 2 never converged (train_loss ~1.0, fold rho 0.02) and was not flagged (`pd.py:175` collapse rule only checks pred_sd); (b) QLoRA heads underfit (`llm.py:89-90`, no feature normalisation, lr_head 1e-3).
- (historical) C1 bugs fixed in c2-r1: (a) every mdeberta fine-tuning job failed (`Attempting to unscale FP16 gradients`: backbone loaded in fp16 under transformers 5.20.2) -> no mdeberta FT numbers; (b) frozen+ridge crashes on PV (1-D Ridge output indexed `P[:, 0]`) -> frozen row is NN only.
- Light-floor grouped-CV numbers (target-level Spearman, mean±SD over 3 seeds; best non-oracle floor per set: char n-gram ridge on the part strings (Mod/Head or Base/Particle) except DE PV, where the best is `ridge_char_target` at 0.022 and the parts floor is -0.035): EN NN 0.382±0.019, DE NN 0.471±0.009, EN PV 0.324±0.033, DE PV 0.022±0.036 (char n-grams carry no signal for DE PV; note the "ridge on the target" overfits: RMSE not better than constant). Oracle target mean (upper bound for any target-only system): context-level rho 0.78 / 0.85 / 0.70 / 0.80.

## Next step
1. DONE: C1 ingested (cycles.md C1, runs.csv `C1-*`). Data path via the private HF dataset works on Kaggle.
2. DONE (2026-12-03, CPU-tested, 41 unit tests): fixes (fp32 fine-tuned backbones + `assert_fp32_trainable`, frozen PV 1-D bug, per-family smoke fits) and the mandatory harness fix (absolute HARD_STOP = start + budget - 1.25 h, measured-prior x 1.3 start rule, atomic partial zip after every unit, `timeout` + TERM trap, setsid background groups, heartbeat).
3. RELEASED and RAN: c2-r1 (stage `c2_r1`, 6 sessions, budget_hours 9; cycles.md C2 lists session -> arms and GPU-h; about 26 GPU-h central). Release with `gh release create c2-r1 --target main ...` after the owner's go (CLAUDE.md: no release without asking).
4. After the round: fetch the zips, unzip C1 and C2 runs, run `python -I scripts/compare_runs.py --runs <dirs> --ref xlmr-large__span__multi --out results/c2_compare`, decide H2 per cycles.md C2, fill runs.csv / PAPER_PLAN.
5. User (still open): Codabench metric / format / dates check, and the transductive-use rule (open question 6).
6. DONE 2026-12-04: c2-r1 ingested (cycles.md C2 Result, runs.csv `C2-*`, 202 rows).
7. NEXT: builder fixes C2 issues (a) collapse check + retry, (b) QLoRA head normalisation; then propose c3-r1 (1 session, about 3.5 GPU-h): mdeberta span multi seeds 7/99 + rerun s42, mdeberta pd_nopool 3 seeds, pd_pooled s2024 fold 2 redo, optional fixed QLoRA seed 42. Then final-system retrain on all targets (January).

## Open questions and unverified items (user to check on Codabench page 17971)
1. Exact metric definitions: is Spearman over all contexts or per target (or averaged over targets)? What exactly is the "context-variance correlation"? RMSE on raw ratings? Are the NN modifier and head rankings scored separately and averaged? Is there one overall leaderboard score and how are EN/DE/NN/PV combined?
2. Submission format: file names, columns, ID column, separators, header, one zip for all sets or per set, must all four sets be present, are partial submissions allowed; number of submissions per day/total in each phase.
3. Rules for LLMs: are open-weights LLMs fine, are commercial APIs banned or only discouraged; must external models be documented; are published ratings of the targets forbidden (including pretrained models trained on them); is a system description paper required.
4. Is the test split exactly 80/20 by target and disjoint from the training targets, are test contexts given with the same columns (no gold), and is there a labelled dev set; exact dates (practice end, evaluation window).
5. Data license and whether the files may be uploaded to a private Kaggle dataset.
6. Rules: may a system use the OTHER (unlabelled) test contexts of the same test target at prediction time (transductive set pooling, arm `pd_pooled`)? Needed before `pd_pooled` can be submitted; it does not block running it.
