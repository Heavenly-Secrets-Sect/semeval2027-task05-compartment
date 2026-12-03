#!/usr/bin/env bash
# One Kaggle session. Contract: resume-safe, exactly one zip in $CI_OUTPUT_DIR, non-zero exit on failure.
# Launcher clones the repo into /kaggle/temp/repo; nothing is installed yet.
set -euo pipefail
SESSION="${1:?session}"
STAGE="${STAGE:-smoke}"
OUT="${CI_OUTPUT_DIR:-/kaggle/working}"
WORK="${CI_WORK_DIR:-/kaggle/temp/work}"
mkdir -p "$OUT" "$WORK"
export SESSION_T0="$(date +%s)"
export BUDGET_HOURS="${BUDGET_HOURS:-7.5}"
# Everything below is logged into the zip; on any non-zero exit the whole work dir is zipped as *_FAILED.zip.
exec > >(tee -a "$WORK/session.log") 2>&1
on_exit() {
  rc=$?
  if [ "$rc" -ne 0 ]; then
    echo "FAILED rc=$rc stage=$STAGE session=$SESSION" | tee -a "$WORK/session.log" || true
    ( cd "$WORK" && zip -qr "$OUT/${STAGE}_s${SESSION}_FAILED.zip" . ) || true
  fi
}
trap on_exit EXIT

nvidia-smi -L | grep -q GPU || { echo "no GPU" >&2; exit 2; }
ROOT="$(cd "$(dirname "$0")" && pwd)"
PACK="$WORK"
case "$STAGE" in
  smoke)
    nvidia-smi > "$WORK/gpu.txt"
    echo "session=$SESSION stage=$STAGE sha=${CI_SHA:-unknown}" > "$WORK/info.txt"
    ;;
  c1_smoke|c1_night)
    # C1 (Khoi dong): fine-tuned multilingual encoders vs the light floors, grouped CV by target.
    # Session 1 = xlmr-base (span, cls; per-language + multilingual) + frozen xlmr-base ridge + xlmr-large span tail.
    # Session 2 = mdeberta-v3-base (span, cls) + frozen mdeberta ridge + xlmr-large span tail (other seed).
    # The training data is login-gated and NOT in the repo: it must be provided (see STATUS.md); the smoke gate fails fast without it.
    PACK="$WORK/c1"
    mkdir -p "$PACK"
    pip install -q -r "$ROOT/requirements.txt" || echo "WARN pip requirements failed"
    pip install -q sentencepiece protobuf || echo "WARN sentencepiece install failed"
    # The training data is login-gated, so it lives in a PRIVATE Hugging Face dataset and is read with the HF_TOKEN that the bot passes in
    # (kaggle-run.yml `secrets`). The token is never printed. The files go OUTSIDE $WORK so they can never end up in a result zip.
    if [ -z "${COMPARTMENT_DATA:-}" ] && [ -n "${HF_TOKEN:-}" ]; then
      DATA_DIR="${CI_DATA_DIR:-/kaggle/temp/hfdata}"
      python3 - "$DATA_DIR" <<'PY' || echo "WARN HF data download failed (the smoke gate will say DATA NOT FOUND)"
import os, sys
from huggingface_hub import snapshot_download
p = snapshot_download(repo_id="kietnt0603/semeval2027-task05-compartment-data", repo_type="dataset",
                      token=os.environ["HF_TOKEN"], local_dir=sys.argv[1])
print("hf data files:", sorted(os.listdir(os.path.join(p, "train"))))
PY
      export COMPARTMENT_DATA="$DATA_DIR/train"
    fi
    unset HF_TOKEN   # not needed any more: keep it out of every child process
    export PYTHONPATH="$ROOT/src" TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
    NG=$(nvidia-smi -L | grep -c GPU); [ "$NG" -gt 2 ] && NG=2
    # smoke gate: non-zero exit within minutes if imports, data, tokenization, one real 1-epoch fit or the output format are broken
    CUDA_VISIBLE_DEVICES=0 python3 -m compartment.stage smoke --out "$PACK" --session "$SESSION"
    if [ "$STAGE" = "c1_night" ]; then
      pids=(); rc=0
      rm -rf "$PACK/claims"   # a rerun in the same dir must not skip jobs that an earlier cut-short run had claimed
      for ((g=0; g<NG; g++)); do
        CUDA_VISIBLE_DEVICES=$g python3 -m compartment.stage work --out "$PACK" --session "$SESSION" --worker "$g" --workers "$NG" & pids+=($!)
      done
      for p in "${pids[@]}"; do wait "$p" || rc=1; done
      [ "$rc" -eq 0 ] || echo "WARN a worker exited non-zero (partial results are still zipped)"
      # report: aggregates job.json files, recomputes the light floors on CPU (about 1 minute), writes KILL_VERDICT.txt
      python3 -m compartment.stage report --out "$PACK" --session "$SESSION" || echo "WARN report failed"
      cat "$PACK/KILL_VERDICT.txt" || true
    fi
    ;;
  *)
    echo "unknown STAGE=$STAGE" >&2; exit 3 ;;
esac

# Zip the stage dir (never the task data or caches).
cp "$WORK/session.log" "$PACK/session.log" 2>/dev/null || true
( cd "$PACK" && zip -qr "$OUT/${STAGE}_s${SESSION}.zip" . -x "claims/*" )
ls -l "$OUT"
