#!/usr/bin/env bash
# One Kaggle session.  Contract: resume-safe, one final zip in $CI_OUTPUT_DIR (plus a rolling *_partial.zip while it runs),
# non-zero exit on failure.  The launcher clones the repo into /kaggle/temp/repo; nothing is installed yet.
#
# Harness (BIG-ROUND brief; a session killed at Kaggle's hard limit must still leave results):
#   SESSION_T0 is taken on the first line; HARD_STOP = SESSION_T0 + (BUDGET_HOURS - 1.25) h (the bot's hard limit is
#   budget_hours + 0.5 h).  Python workers never START a unit whose measured prior x 1.3 would cross HARD_STOP
#   (compartment/harness.py).  After every unit (and every 10 min from the wait loop) an atomic
#   <stage>_s<k>_partial.zip (results + logs only) is written to $OUT; the final <stage>_s<k>.zip or _FAILED.zip replaces
#   it.  The main work runs under `timeout` until HARD_STOP + 30 min; TERM is trapped and still zips.  Background
#   processes run under setsid and their process groups are killed at the end instead of an unbounded wait.
[ "${_C_INNER:-0}" = "1" ] || SESSION_T0="$(date +%s)"   # FIRST statement; the inner body inherits the outer T0
set -euo pipefail
SESSION="${1:?session}"
STAGE="${STAGE:-smoke}"
OUT="${CI_OUTPUT_DIR:-/kaggle/working}"
WORK="${CI_WORK_DIR:-/kaggle/temp/work}"
BUDGET_HOURS="${BUDGET_HOURS:-9}"
ROOT="$(cd "$(dirname "$0")" && pwd)"
HARD_STOP="${HARD_STOP:-$(awk -v t="$SESSION_T0" -v b="$BUDGET_HOURS" 'BEGIN{printf "%d", t + (b - 1.25) * 3600}')}"
case "$STAGE" in c1_*) PACK="$WORK/c1" ;; c2_*) PACK="$WORK/c2" ;; c3_*) PACK="$WORK/c3" ;; c4_*) PACK="$WORK/c4" ;; ff_*) PACK="$WORK/ff" ;; *) PACK="$WORK/$STAGE" ;; esac
export HF_HOME="${HF_HOME:-/kaggle/temp/hf}"   # model cache outside $WORK (never zipped)
SESSION_LOG="$WORK/session.log"
PGID_FILE="$WORK/bg_pgids"
export SESSION_T0 BUDGET_HOURS HARD_STOP STAGE SESSION_LOG PACK OUT WORK ROOT
export SESSION_ID="$SESSION" CI_OUTPUT_DIR="$OUT"
export PYTHONPATH="$ROOT/src" TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export C2_CACHE="${C2_CACHE:-/kaggle/temp/c2cache}"   # big feature caches: never inside $PACK (never zipped)
FINAL="${STAGE}_s${SESSION}.zip"; PARTIAL="${STAGE}_s${SESSION}_partial.zip"
# final fit (ff_*): weights and the upload token live OUTSIDE $WORK (never zipped); PHASE = test | trial (ff_test)
export FF_WEIGHTS="${FF_WEIGHTS:-/kaggle/temp/ffweights}" FF_TRIAL="${FF_TRIAL:-/kaggle/temp/fftrial}"
export FF_TOKEN_FILE="${FF_TOKEN_FILE:-/kaggle/temp/.ff_hf_token}" PHASE="${PHASE:-test}"

hb() {  # heartbeat line with elapsed and remaining time
  local now; now=$(date +%s)
  echo "[$(date +%H:%M:%S)] HEARTBEAT $* | elapsed $(( (now - SESSION_T0) / 60 )) min | to HARD_STOP $(( (HARD_STOP - now) / 60 )) min"
}

# ====================================================================== inner body (runs under timeout)
if [ "${_C_INNER:-0}" = "1" ]; then
  trap 'echo "inner: TERM received"; exit 143' TERM
  NG=$( { nvidia-smi -L 2>/dev/null || true; } | grep -c GPU || true); [ "$NG" -gt 2 ] && NG=2
  bg() {  # bg <name> <cmd...>: start in its own process group (setsid) and record the group for the final kill
    local name="$1"; shift
    setsid "$@" & local p=$!
    echo "$p" >> "$PGID_FILE"; echo "started $name pid/pgid $p"
    BG_PIDS+=("$p")
  }
  wait_deadline() {  # wait for BG_PIDS, but never past HARD_STOP + 20 min; partial zip + heartbeat every 10 min
    local last=0 now alive
    while :; do
      alive=0
      for p in "${BG_PIDS[@]}"; do
        if kill -0 "$p" 2>/dev/null && [ "$(ps -o stat= -p "$p" 2>/dev/null | cut -c1)" != "Z" ]; then alive=$((alive + 1)); fi
      done
      [ "$alive" -eq 0 ] && break
      now=$(date +%s)
      if [ "$now" -gt $((HARD_STOP + 1200)) ]; then echo "DEADLINE: $alive background process(es) still alive at HARD_STOP+20min: killing"; break; fi
      if [ $((now - last)) -ge 600 ]; then
        hb "waiting on $alive process(es)"
        python3 -m compartment.harness zip --pack "$PACK" --out "$OUT" --name "$PARTIAL" --extra "$SESSION_LOG" > /dev/null || true
        last=$now
      fi
      sleep 30
    done
  }
  BG_PIDS=()
  case "$STAGE" in
    smoke)
      nvidia-smi > "$PACK/gpu.txt"
      echo "session=$SESSION stage=$STAGE sha=${CI_SHA:-unknown}" > "$PACK/info.txt"
      ;;
    c1_smoke|c1_night)
      # C1 (historical, tag c1-night-001): kept runnable; see cycles.md C1.
      CUDA_VISIBLE_DEVICES=0 python3 -m compartment.stage smoke --out "$PACK" --session "$SESSION"
      if [ "$STAGE" = "c1_night" ]; then
        for ((g=0; g<NG; g++)); do
          bg "c1 worker $g" env CUDA_VISIBLE_DEVICES=$g python3 -m compartment.stage work --out "$PACK" --session "$SESSION" --worker "$g" --workers "$NG"
        done
        wait_deadline
        python3 -m compartment.stage report --out "$PACK" --session "$SESSION" || echo "WARN report failed"
      fi
      ;;
    c2_smoke|c2_r1)
      # C2 (tag c2-r1): sessions 1-6, see src/compartment/c2.py and cycles.md C2.
      hb "smoke gate start"
      CUDA_VISIBLE_DEVICES=0 python3 -m compartment.c2 smoke --out "$PACK" --session "$SESSION"
      hb "smoke gate passed"
      if [ "$STAGE" = "c2_r1" ]; then
        if [ "$SESSION" = "5" ]; then
          CUDA_VISIBLE_DEVICES=0 python3 -m compartment.c2 prep --out "$PACK" --session "$SESSION"
          bg "gbm (CPU)" env CUDA_VISIBLE_DEVICES="" python3 -m compartment.c2 gbm --out "$PACK" --session "$SESSION"
        fi
        for ((g=0; g<NG; g++)); do
          bg "worker $g" env CUDA_VISIBLE_DEVICES=$g python3 -m compartment.c2 work --out "$PACK" --session "$SESSION" --worker "$g"
        done
        wait_deadline
      fi
      ;;
    c3_r1)
      # C3 (tag c3-r1): sessions 1-7, see src/compartment/c3.py and cycles.md C3.  The end-to-end self-smoke of this
      # session's own families runs first and exits non-zero on any FAIL (set -e).
      hb "self-smoke start"
      CUDA_VISIBLE_DEVICES=0 python3 -m compartment.c3 smoke --out "$PACK" --session "$SESSION"
      hb "self-smoke passed"
      for ((g=0; g<NG; g++)); do
        bg "worker $g" env CUDA_VISIBLE_DEVICES=$g python3 -m compartment.c3 work --out "$PACK" --session "$SESSION" --worker "$g"
      done
      wait_deadline
      ;;
    c4_r1)
      # C4 (tag c4-r1): sessions 1-6, see src/compartment/c4.py and cycles.md C4.  End-to-end self-smoke of this
      # session's own families first (real models, train mode, real micro-batch, padded to the real max_len, real
      # scorer, partial zip read back); any FAIL exits non-zero here (set -e), before any real work.
      hb "self-smoke start"
      CUDA_VISIBLE_DEVICES=0 python3 -m compartment.c4 smoke --out "$PACK" --session "$SESSION"
      hb "self-smoke passed"
      if [ "$SESSION" = "2" ]; then
        # GPU 1 starts training at once; GPU 0 first builds the LaBSE features for the gbm arms (fail fast), then trains
        [ "$NG" -gt 1 ] && bg "worker 1" env CUDA_VISIBLE_DEVICES=1 python3 -m compartment.c4 work --out "$PACK" --session "$SESSION" --worker 1
        CUDA_VISIBLE_DEVICES=0 python3 -m compartment.c4 prep --out "$PACK" --session "$SESSION"
        bg "gbm (CPU)" env CUDA_VISIBLE_DEVICES="" python3 -m compartment.c4 gbm --out "$PACK" --session "$SESSION"
        bg "worker 0" env CUDA_VISIBLE_DEVICES=0 python3 -m compartment.c4 work --out "$PACK" --session "$SESSION" --worker 0
      else
        for ((g=0; g<NG; g++)); do
          bg "worker $g" env CUDA_VISIBLE_DEVICES=$g python3 -m compartment.c4 work --out "$PACK" --session "$SESSION" --worker "$g"
        done
      fi
      wait_deadline
      ;;
    ff_r1)
      # FINAL FIT before the test release (tag ff-r1): src/compartment/ff.py, cycles.md FF.  Self-smoke of the real
      # path first (both members: train mode, real micro-batch, longest rows padded to max_len, fp16 save, reload
      # check, upload under smoke/; HF upload of a tiny file; official writer + validator; partial zip): any FAIL
      # exits non-zero here, before the 16 full fits.
      hb "self-smoke start"
      CUDA_VISIBLE_DEVICES=0 python3 -m compartment.ff smoke --out "$PACK"
      hb "self-smoke passed"
      for ((g=0; g<NG; g++)); do
        bg "worker $g" env CUDA_VISIBLE_DEVICES=$g python3 -m compartment.ff work --out "$PACK" --worker "$g"
      done
      wait_deadline
      ;;
    ff_test)
      # TEST-TIME stage (CPU; PHASE=test after the release, PHASE=trial = practice fallback): src/compartment/fftest.py
      hb "self-smoke start (phase $PHASE)"
      python3 -m compartment.fftest smoke --out "$PACK" --phase "$PHASE"
      hb "self-smoke passed"
      python3 -m compartment.fftest predict --out "$PACK" --phase "$PHASE"
      ;;
    *) echo "unknown STAGE=$STAGE" >&2; exit 3 ;;
  esac
  hb "inner body done"
  exit 0
fi

# ====================================================================== outer wrapper
mkdir -p "$OUT" "$WORK" "$PACK" "$C2_CACHE"
: > "$PGID_FILE"
exec > >(tee -a "$SESSION_LOG") 2>&1
echo "session=$SESSION stage=$STAGE sha=${CI_SHA:-unknown} budget_h=$BUDGET_HOURS SESSION_T0=$SESSION_T0 HARD_STOP=$HARD_STOP"

kill_bg() {
  [ -s "$PGID_FILE" ] || return 0
  while read -r pg; do kill -TERM -- "-$pg" 2>/dev/null || true; done < "$PGID_FILE"
  sleep 10
  while read -r pg; do kill -KILL -- "-$pg" 2>/dev/null || true; done < "$PGID_FILE"
  : > "$PGID_FILE"
}
write_final() {  # write_final <rc>
  local name="$FINAL"; [ "$1" -ne 0 ] && name="${STAGE}_s${SESSION}_FAILED.zip"
  cp "$SESSION_LOG" "$PACK/session.log" 2>/dev/null || true
  if ! python3 -m compartment.harness zip --pack "$PACK" --out "$OUT" --name "$name" --remove "$PARTIAL"; then
    echo "WARN python zip failed, falling back to zip(1)"
    ( cd "$PACK" && zip -qr "$OUT/$name" . -x "claims/*" -x "*.tsv" ) || true
    rm -f "$OUT/$PARTIAL"
  fi
  ls -l "$OUT"
}
on_exit() {
  local rc=$?
  trap - EXIT TERM INT
  rm -f "$FF_TOKEN_FILE" 2>/dev/null || true
  [ "$rc" -ne 0 ] && echo "FAILED rc=$rc stage=$STAGE session=$SESSION"
  kill_bg
  write_final "$rc"
  exit "$rc"
}
trap on_exit EXIT
trap 'echo "outer: TERM/INT received, zipping"; exit 143' TERM INT

if [ "$STAGE" != "ff_test" ]; then nvidia-smi -L | grep -q GPU || { echo "no GPU" >&2; exit 2; }; fi

# ---- setup (bounded): pip, private data download (C1/C2 kept as they ran; C3 below is fail-fast) with the bot-injected HF_TOKEN (outside $WORK), then drop the token
case "$STAGE" in
  ff_r1|ff_test)
    # pinned environment = the c4-r1 pins (requirements-c4.txt = what c3-r1 ran; c4-r1 s2/s4/s5 ran on it); never -U
    env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN timeout 1500 pip install -q -r "$ROOT/requirements-c4.txt" 2>&1 | tee "$PACK/pip_install.log"
    pip freeze > "$PACK/pip_freeze.txt" 2>/dev/null || true
    EST=ff; [ "$STAGE" = "ff_test" ] && EST=fftest
    python3 -m compartment.envcheck --stage "$EST" | tee "$PACK/env.txt"
    [ "${PIPESTATUS[0]}" -eq 0 ] || { echo "FATAL: environment check failed" >&2; exit 6; }
    [ -n "${HF_TOKEN:-}" ] || { echo "FATAL: no HF_TOKEN (manifest secrets: write-scoped token needed)" >&2; exit 6; }
    ( umask 077; printf '%s' "$HF_TOKEN" > "$FF_TOKEN_FILE" )   # read by compartment.hfio only; removed on exit
    mkdir -p "$FF_WEIGHTS" "$FF_TRIAL"
    timeout 600 python3 -m compartment.hfio ensure || { echo "FATAL: private HF repo not usable (token scope?)" >&2; exit 8; }
    DATA_DIR="${CI_DATA_DIR:-/kaggle/temp/hfdata}"
    if [ "$STAGE" = "ff_r1" ]; then
      if [ -z "${COMPARTMENT_DATA:-}" ]; then
        timeout 900 python3 - "$DATA_DIR" <<'PY' || { echo "FATAL: HF data download failed" >&2; exit 6; }
import os, sys
from huggingface_hub import snapshot_download
p = snapshot_download(repo_id="kietnt0603/semeval2027-task05-compartment-data", repo_type="dataset",
                      token=os.environ["HF_TOKEN"], local_dir=sys.argv[1], allow_patterns=["train/*"])
print("hf data files:", sorted(os.listdir(os.path.join(p, "train"))))
PY
        export COMPARTMENT_DATA="$DATA_DIR/train"
      fi
      timeout 900 python3 -m compartment.ff trial --dest "$FF_TRIAL" || { echo "FATAL: trial input not available (put en-nn-trial.tsv/en-pv-trial.tsv under trial/ in the data repo)" >&2; exit 6; }
      hb "bases: $(python3 -m compartment.ff models)"
      timeout 2400 python3 -m compartment.ff bases --out "$PACK" || { echo "FATAL: base model download failed" >&2; exit 7; }
      export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1   # training is offline; uploads run in their own online process
    elif [ "$PHASE" = "test" ]; then
      # TEST DAY: the owner puts the 4 released files under test/ of the private data repo (STATUS.md "Test day")
      timeout 900 python3 - "$DATA_DIR" <<'PY' || { echo "FATAL: test input download failed (test/ in the data repo?)" >&2; exit 6; }
import os, sys
from huggingface_hub import snapshot_download
p = snapshot_download(repo_id="kietnt0603/semeval2027-task05-compartment-data", repo_type="dataset",
                      token=os.environ["HF_TOKEN"], local_dir=sys.argv[1], allow_patterns=["test/*"])
fs = sorted(os.listdir(os.path.join(p, "test")))
print("hf test files:", fs)
assert fs, "test/ is empty"
PY
      export COMPARTMENT_TEST="${COMPARTMENT_TEST:-$DATA_DIR/test}"
    fi
    ;;
  c4_*)
    # pinned environment = exactly what c3-r1 ran (requirements-c4.txt; hardening rule 2); never -U; extras only for
    # the session that needs them; a pip failure stops the session here (pipefail + set -e)
    env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN timeout 1500 pip install -q -r "$ROOT/requirements-c4.txt" 2>&1 | tee "$PACK/pip_install.log"
    pin() { grep -E "^$1==" "$ROOT/requirements-c4-extra.txt"; }
    case "$SESSION" in
      2) env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN timeout 900 pip install -q "$(pin lightgbm)" "$(pin wordfreq)" 2>&1 | tee -a "$PACK/pip_install.log" ;;
      6) want=$(pin bitsandbytes | cut -d= -f3)
         have=$(python3 -c "import bitsandbytes as b; print(b.__version__)" 2>/dev/null || echo none)
         if [ "$have" != "$want" ]; then
           env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN timeout 900 pip install -q "$(pin bitsandbytes)" 2>&1 | tee -a "$PACK/pip_install.log"
         fi ;;
    esac
    pip freeze > "$PACK/pip_freeze.txt" 2>/dev/null || true
    python3 -m compartment.envcheck --stage c4 --session "$SESSION" | tee "$PACK/env.txt"
    [ "${PIPESTATUS[0]}" -eq 0 ] || { echo "FATAL: environment check failed" >&2; exit 6; }
    [ -n "${HF_TOKEN:-}" ] || [ -n "${COMPARTMENT_DATA:-}" ] || { echo "FATAL: no HF_TOKEN (manifest secrets) and no COMPARTMENT_DATA" >&2; exit 6; }
    if [ -z "${COMPARTMENT_DATA:-}" ]; then
      DATA_DIR="${CI_DATA_DIR:-/kaggle/temp/hfdata}"
      timeout 900 python3 - "$DATA_DIR" <<'PY' || { echo "FATAL: HF data download failed" >&2; exit 6; }
import os, sys
from huggingface_hub import snapshot_download
p = snapshot_download(repo_id="kietnt0603/semeval2027-task05-compartment-data", repo_type="dataset",
                      token=os.environ["HF_TOKEN"], local_dir=sys.argv[1])
print("hf data files:", sorted(os.listdir(os.path.join(p, "train"))))
PY
      export COMPARTMENT_DATA="$DATA_DIR/train"
    fi
    MODELS="$(python3 -m compartment.c4 models --session "$SESSION")"
    hb "prefetch: $MODELS"
    timeout 2400 python3 -m compartment.prefetch $MODELS || { echo "FATAL: model prefetch failed (gated access?)" >&2; exit 7; }
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    ;;
  c3_*)
    # pinned environment (hardening rule 2): the Kaggle image defaults that ran c2-r1 (torch 2.11.0+cu130,
    # transformers 5.20.2); never -U; exact pins in requirements-c3.txt; anything missing -> fail fast
    env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN timeout 1500 pip install -q -r "$ROOT/requirements-c3.txt" 2>&1 | tee "$PACK/pip_install.log"
    case "$SESSION" in 4|5|6)
      # install each fallback pin ONLY if that package is missing: never downgrade a working image copy (checker, 2026-12-04)
      for pkg in peft bitsandbytes; do
        if ! python3 -c "import $pkg" 2>/dev/null; then
          pin=$(grep -E "^$pkg==" "$ROOT/requirements-c3-llm.txt")
          env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN timeout 900 pip install -q "$pin" 2>&1 | tee -a "$PACK/pip_install.log"
        fi
      done
      python3 -c "import peft, bitsandbytes; print('peft', peft.__version__, 'bitsandbytes', bitsandbytes.__version__)" \
        || { echo "FATAL: peft/bitsandbytes not importable" >&2; exit 6; } ;;
    esac
    pip freeze > "$PACK/pip_freeze.txt" 2>/dev/null || true
    python3 -m compartment.envcheck | tee "$PACK/env.txt"
    [ "${PIPESTATUS[0]}" -eq 0 ] || { echo "FATAL: environment check failed" >&2; exit 6; }
    [ -n "${HF_TOKEN:-}" ] || [ -n "${COMPARTMENT_DATA:-}" ] || { echo "FATAL: no HF_TOKEN (manifest secrets) and no COMPARTMENT_DATA" >&2; exit 6; }
    if [ -z "${COMPARTMENT_DATA:-}" ]; then
      DATA_DIR="${CI_DATA_DIR:-/kaggle/temp/hfdata}"
      timeout 900 python3 - "$DATA_DIR" <<'PY' || { echo "FATAL: HF data download failed" >&2; exit 6; }
import os, sys
from huggingface_hub import snapshot_download
p = snapshot_download(repo_id="kietnt0603/semeval2027-task05-compartment-data", repo_type="dataset",
                      token=os.environ["HF_TOKEN"], local_dir=sys.argv[1])
print("hf data files:", sorted(os.listdir(os.path.join(p, "train"))))
PY
      export COMPARTMENT_DATA="$DATA_DIR/train"
    fi
    # prefetch EVERY model this session uses (gated Llama with the bot token), then go offline: no later step needs
    # the token or the network for models (a failed download stops the session here, before any training)
    MODELS="$(python3 -m compartment.c3 models --session "$SESSION")"
    hb "prefetch: $MODELS"
    timeout 2400 python3 -m compartment.prefetch $MODELS || { echo "FATAL: model prefetch failed (gated access?)" >&2; exit 7; }
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    ;;
  c1_*|c2_*)
    env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN timeout 1500 pip install -q -r "$ROOT/requirements.txt" || echo "WARN pip requirements failed"
    if [ "$STAGE" = "c2_r1" ] || [ "$STAGE" = "c2_smoke" ]; then
      if [ "$SESSION" = "5" ]; then
        env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN timeout 900 pip install -q "peft>=0.13" "bitsandbytes>=0.45" || echo "WARN peft/bitsandbytes install failed (the smoke gate will fail on the LLM)"
        env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN timeout 600 pip install -q lightgbm || echo "WARN lightgbm install failed (gbm arms fall back to sklearn HGB, logged)"
        env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN timeout 600 pip install -q wordfreq || echo "WARN wordfreq install failed (frequency features are zeros, logged)"
      fi
    fi
    if [ -z "${COMPARTMENT_DATA:-}" ] && [ -n "${HF_TOKEN:-}" ]; then
      DATA_DIR="${CI_DATA_DIR:-/kaggle/temp/hfdata}"
      timeout 900 python3 - "$DATA_DIR" <<'PY' || echo "WARN HF data download failed (the smoke gate will say DATA NOT FOUND)"
import os, sys
from huggingface_hub import snapshot_download
p = snapshot_download(repo_id="kietnt0603/semeval2027-task05-compartment-data", repo_type="dataset",
                      token=os.environ["HF_TOKEN"], local_dir=sys.argv[1])
print("hf data files:", sorted(os.listdir(os.path.join(p, "train"))))
PY
      export COMPARTMENT_DATA="$DATA_DIR/train"
    fi
    ;;
esac
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN || true   # never needed again: data and (C3) every model incl. gated ones are fetched above
rm -rf "$PACK/claims"   # a rerun in the same dir must not skip units that a cut-short run had claimed
hb "setup done"

# ---- main work under timeout (until HARD_STOP + 30 min, then TERM, then KILL 5 min later)
SECS=$(( HARD_STOP + 1800 - $(date +%s) ))
[ "$SECS" -gt 60 ] || { echo "no time left before HARD_STOP" >&2; exit 4; }
set +e
_C_INNER=1 timeout --signal=TERM --kill-after=300 "$SECS" bash "$ROOT/run_kaggle.sh" "$SESSION"
rc=$?
set -e
[ "$rc" -eq 124 ] && echo "TIMEOUT: the main work reached HARD_STOP + 30 min and was terminated (partial results are zipped)"
kill_bg
if { [ "$STAGE" = "c3_r1" ] || [ "$STAGE" = "c4_r1" ]; } && [ "$rc" -eq 0 ]; then
  # report + completeness: a missing/failed job (FAILED, FAILED_TRAINING, deadline skip) makes the session exit 5
  RMOD="compartment.${STAGE%%_*}"
  timeout 1200 python3 -m "$RMOD" report --out "$PACK" --session "$SESSION" || { echo "REPORT FAILED or no job completed"; rc=5; }
  cat "$PACK/REPORT.md" 2>/dev/null || true
  python3 - "$PACK/report.json" <<'PY' || rc=5
import json, sys
st = json.load(open(sys.argv[1]))["status"]
bad = st["missing_jobs"] or st["failed_units"] or st["failed_training"]
print("COMPLETENESS:", "OK" if not bad else f"INCOMPLETE missing={st['missing_jobs']} failed={st['failed_units']} failed_training={st['failed_training']}")
sys.exit(1 if bad else 0)
PY
fi
if [ "$STAGE" = "ff_r1" ] || [ "$STAGE" = "ff_test" ]; then
  # report + completeness (ff_r1: 16 fits uploaded + trial files + MANIFEST upload; ff_test: every model predicted,
  # official files written, zipped and validated); any gap -> exit 5 (the zip still carries what exists)
  if [ "$STAGE" = "ff_r1" ]; then
    if ! timeout 1800 python3 -m compartment.ff report --out "$PACK"; then echo "REPORT: INCOMPLETE (see REPORT.md)"; [ "$rc" -ne 0 ] || rc=5; fi
  else
    if ! timeout 1200 python3 -m compartment.fftest report --out "$PACK" --phase "$PHASE"; then echo "REPORT: INCOMPLETE (see REPORT.md)"; [ "$rc" -ne 0 ] || rc=5; fi
  fi
  cat "$PACK/REPORT.md" 2>/dev/null || true
fi
if [ "$STAGE" = "c2_r1" ] || [ "$STAGE" = "c2_smoke" ]; then
  # report: tables per arm and set (all metrics, mean±SD over seeds) + in-session paired bootstrap; bounded
  timeout 1200 python3 -m compartment.c2 report --out "$PACK" --session "$SESSION" || echo "WARN report failed"
  cat "$PACK/REPORT.md" 2>/dev/null || true
fi
hb "session end rc=$rc"
exit "$rc"
