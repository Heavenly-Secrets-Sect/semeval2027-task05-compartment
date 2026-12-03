# STATUS: semeval2027-task05-compartment
Last updated: 2026-12-03. Update this file at the end of every working session. Research details: RESEARCH.md. Items marked **[unverified]** were not confirmed from the task page or the data files.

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
- Phase: Khoi dong, C0 done locally (light floors), C1 (stage `c1_night`) PREPARED, not run, not released.
- Light-floor grouped-CV numbers (target-level Spearman, mean±SD over 3 seeds; best non-oracle floor per set: char n-gram ridge on the part strings (Mod/Head or Base/Particle) except DE PV, where the best is `ridge_char_target` at 0.022 and the parts floor is -0.035): EN NN 0.382±0.019, DE NN 0.471±0.009, EN PV 0.324±0.033, DE PV 0.022±0.036 (char n-grams carry no signal for DE PV; note the "ridge on the target" overfits: RMSE not better than constant). Oracle target mean (upper bound for any target-only system): context-level rho 0.78 / 0.85 / 0.70 / 0.80.

## Next step
1. DONE 2026-12-03: the training TSVs are in the PRIVATE Hugging Face dataset `kietnt0603/semeval2027-task05-compartment-data` (folder `train/`). `run_kaggle.sh` downloads it with the `HF_TOKEN` that the bot injects (manifest `secrets`), into `/kaggle/temp/hfdata` (outside the result zip), and never prints the token. Needs the bot var `CI_PASS_SECRETS=HF_TOKEN` to be DEPLOYED first (commit 8d749d4 in message-talisman, not deployed yet): until then the bot answers 400 to this manifest. Keep the dataset private (licence unverified).
2. Orchestrator: push and release `c1-night-001` after the independent check (2 sessions).
3. Read `KILL_VERDICT.txt`; ingest into cycles.md C1 and runs.csv.

## Open questions and unverified items (user to check on Codabench page 17971)
1. Exact metric definitions: is Spearman over all contexts or per target (or averaged over targets)? What exactly is the "context-variance correlation"? RMSE on raw ratings? Are the NN modifier and head rankings scored separately and averaged? Is there one overall leaderboard score and how are EN/DE/NN/PV combined?
2. Submission format: file names, columns, ID column, separators, header, one zip for all sets or per set, must all four sets be present, are partial submissions allowed; number of submissions per day/total in each phase.
3. Rules for LLMs: are open-weights LLMs fine, are commercial APIs banned or only discouraged; must external models be documented; are published ratings of the targets forbidden (including pretrained models trained on them); is a system description paper required.
4. Is the test split exactly 80/20 by target and disjoint from the training targets, are test contexts given with the same columns (no gold), and is there a labelled dev set; exact dates (practice end, evaluation window).
5. Data license and whether the files may be uploaded to a private Kaggle dataset.
