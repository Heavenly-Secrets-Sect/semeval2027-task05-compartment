"""Training sanity checks (C3; hardening brief rule 5; C2 issue (a): a pd_pooled fold that never trained, final
train_loss 1.02, passed the spread-only collapse check).  Pure python.

A fit FAILS its check when any of:
  - final-epoch train loss (z-scored targets; 1.0 = predicting the train mean) > LOSS_MAX[family]
    (healthy C2 folds: mdeberta 0.20-0.29, xlmr-large 0.28-0.31, PD 0.37-0.48; the failed fold 1.02);
  - prediction SD over the held-out rows < PRED_SD_MIN (single-value collapse);
  - PD arms: deviation-head SD < DEV_SD_MIN (failed fold 0.015, healthy ~0.21);
  - non-finite loss/predictions (raised by the fit functions themselves).
fit_checked(): one retry with init seed + RETRY_OFFSET; a second failure raises TrainingFailed (the unit is marked
FAILED_TRAINING, never a result).  In smoke mode (2 optimizer steps) the loss threshold is not applied.
"""
from __future__ import annotations

import math

LOSS_MAX = {"ft": 0.8, "compdist": 0.8, "pd": 0.8, "nnsep": 0.8, "xling": 0.8, "llm": 0.9}
PRED_SD_MIN = 0.02
DEV_SD_MIN = 0.05
RETRY_OFFSET = 1000


class TrainingFailed(RuntimeError):
    pass


def check(info: dict, family: str, smoke: bool = False) -> list[str]:
    """Return the list of failed checks (empty = OK)."""
    bad = []
    fl = info.get("final_loss")
    if not smoke:
        if fl is None or not math.isfinite(float(fl)):
            bad.append(f"final_loss missing/non-finite ({fl})")
        elif float(fl) > LOSS_MAX.get(family, 0.8):
            bad.append(f"final_loss {float(fl):.3f} > {LOSS_MAX.get(family, 0.8)}")
    elif fl is not None and not math.isfinite(float(fl)):
        bad.append(f"final_loss non-finite ({fl})")
    sd = info.get("pred_sd")
    if sd is None or not math.isfinite(float(sd)) or float(sd) < PRED_SD_MIN:
        bad.append(f"pred_sd {sd} < {PRED_SD_MIN}")
    if family == "pd" and not smoke:
        dsd = info.get("dev_sd")
        if dsd is None or float(dsd) < DEV_SD_MIN:
            bad.append(f"dev_sd {dsd} < {DEV_SD_MIN}")
    return bad


def fit_checked(fit, seed: int, family: str, log=print, smoke: bool = False):
    """fit(seed) -> (result tuple whose [1] is the info dict).  Retry once with seed + RETRY_OFFSET."""
    tries = []
    for attempt, s in enumerate((seed, seed + RETRY_OFFSET)):
        res = fit(s)
        info = res[1]
        bad = check(info, family, smoke)
        info["retry"] = attempt
        info["sanity"] = "OK" if not bad else "; ".join(bad)
        if not bad:
            if attempt:
                log(f"SANITY retry OK (seed {s}) after: {tries[0]}")
            return res
        tries.append("; ".join(bad))
        log(f"SANITY FAIL attempt {attempt + 1} (seed {s}): {tries[-1]}" + (" -> retry" if attempt == 0 else ""))
    raise TrainingFailed("FAILED_TRAINING: " + " | ".join(tries))
