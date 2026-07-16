#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/colmap-trellis"

PY="/home/ben/photo3d-pipeline/.venv/bin/python"
JOB="jobs-ai/stage2-phoenix-fresh-hybrid-v1"
SOURCE="phoenix-fresh-hybrid-hq-v1"
BASELINE="phoenix-detail-cumvs-none-v1"

run_patch() {
  local ordinal="$1"
  local run_id="phoenix-detail-cumvs-p${ordinal}-v1"
  local patch_id="patch_${ordinal}_cumvs"
  if [[ -f "$JOB/stage2/runs/$run_id/summary.json" ]]; then
    echo "SKIP:$run_id"
    return
  fi
  echo "START:$run_id"
  "$PY" -m stage2.cli run-hybrid "$JOB" "$run_id" \
    --heldout-source-run "$SOURCE" \
    --target-triangles 500000 \
    --sdf-resolution 256 \
    --samples-per-view 25000 \
    --da3-resolution 504 \
    --da3-window 16 \
    --da3-overlap 4 \
    --cumvs-patches 8 \
    --cumvs-patch-id "$patch_id" \
    --reuse-da3-run "$SOURCE" \
    --reuse-vggt-run "$SOURCE" \
    --reuse-cumvs-run "$SOURCE" \
    --force-coarse-sdf-extraction \
    --detail-diagnostics \
    --detail-baseline-run "$BASELINE"
  echo "DONE:$run_id"
}

for ordinal in 0000 0001 0002 0003 0004 0005 0006 0007; do
  run_patch "$ordinal"
done
