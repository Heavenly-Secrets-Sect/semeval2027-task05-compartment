# STATUS: semeval2027-task05-compartment
Last updated: 2026-12-02. Update this file at the end of every working session. Research details: RESEARCH.md.

## Task
- SemEval-2027 Task 5: ComPartMENT: https://sites.google.com/view/semeval-compartment
- Platform: Codabench 17971 (no approval needed; practice phase open until 9 Jan, trial data EN only for format check)
- Data: Training data in the Codabench Files tab (login needed). EN NN 444 targets/3,480 sentences; EN PV 158/1,557; DE NN 461/3,298; DE PV 158/1,490. Test: 10 Jan 2027. Split 80/20 BY TARGET (test targets unseen).
- Metric: Spearman rho (main), context-variance correlation, RMSE; ratings 0-5. Subtask A noun compounds (modifier and head rankings), B particle verbs; EN and DE.
- Rules: One team per person. External resources and pretrained models allowed if documented; published compositionality ratings of the targets are forbidden; commercial LLM APIs discouraged.
- Dates: Evaluation 10-31 Jan 2027; submit a zip of [lang]-[task]-pred.tsv files.

## Current state
- Phase: Khởi động (not started)
- Not started: training data needs a Codabench login to download.
- Numbers: none yet

## Next step
- User registers and downloads the training files; then grouped-by-target CV baseline (encoder with span pooling).

## Open questions and unverified items
- Nothing blocking besides data access.
