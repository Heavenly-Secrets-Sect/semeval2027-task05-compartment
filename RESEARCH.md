# RESEARCH: semeval2027-task05-compartment
Last updated: 2026-12-02. Not imported by CLAUDE.md (long): read it when planning a cycle. Items marked [U] are unverified.

## Verified facts (Codabench 17971, read 2026-11-28)
- No approval needed; practice phase until 9 Jan; trial data (EN) allows a format check; evaluation 10-31 Jan 2027. One team per person. External resources and pretrained models allowed if documented; published compositionality ratings of the targets are forbidden; commercial LLM APIs discouraged. Teams are encouraged to address explainability of predictions.
- Subtask A noun compounds (two rankings: modifier and head), Subtask B particle verbs; EN and DE; main metric Spearman rho, secondary context-variance correlation and RMSE; test targets are unseen (80/20 split by target), historical vs present-day origin hidden. Training in the Files tab (login): EN NN 444 targets/3,480 sentences, EN PV 158/1,557, DE NN 461/3,298, DE PV 158/1,490.
## Prior work
Stuttgart group (Miletic, Jenkins, Schulte im Walde): in-context and diachronic compositionality (ACL 2025: preview.aclanthology.org/landing_page/2025.acl-long.984.pdf), "Probing BERT for German Compound Semantics" (arxiv 2505.14130), SemEval-2022 Task 2 (arxiv 2204.10050), AdMIRe 2025 (arxiv 2503.15358).
## Candidate methods (estimates on 2xT4)
1. XLM-R-large (or language-specific BERT) regressor with span pooling over the MWE, joint language/subtask tags, 5 seeds: 5-10 GPU-h. Backup: frozen embedding cosine features + ridge.
2. LoRA 7-8B with a regression/ordinal head and multi-sentence aggregation per target: 15-20 GPU-h.
3. Paraphrase-substitution and constituent probing features as ablation.
4. Historical-to-modern transfer and diachronic error analysis (analysis section).
## First cycle and kill criterion
Grouped-by-target CV (leave-targets-out) baseline; kill the LLM line if it does not beat method 1 by more than 1 SD. Never random k-fold (same target in train and validation inflates CV).
## Risks
Memorising per-target means; train data needs a Codabench login; low crowdedness expected (guess).

## Data findings, 2026-12-03 (from the training files; see cycles.md C0)
- The test of "does context matter" is the within-target variance share: NN 12-32% (mostly annotator noise if about 10 raters, **[unverified]**), PV 36-48% (substantially above the noise estimate), so PV is where in-context modelling can beat a target-level lexical model.
- Part identity is predictive: char n-gram ridge on the Mod/Head strings gets DE NN head rho 0.70 at target level; target-level baselines from lexical memory are therefore strong and any fine-tuned encoder must beat them under grouped CV.
- The context does not mark the target; surface forms vary (inflection, German separable verbs). Span pooling needs the heuristic `spans.py` (coverage 96-100%).
