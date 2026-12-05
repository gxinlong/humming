#!/usr/bin/env bash
set -euo pipefail
cd /gxl-workspace/humming_h800_20261205
source /opt/sglang-cu130/bin/activate
export CUDA_VISIBLE_DEVICES=0 HUMMING_LINEINFO=1
export HUMMING_CACHE_DIR=/gxl-workspace/humming_h800_20261205/cache_source
for variant in baseline final; do
  root=profile/${variant}-source
  mkdir -p "$root/harness" "$root/reports" "$root/analysis"
  cp harness/bench_humming.py "$root/harness/"
  args=()
  if [ "$variant" = final ]; then
    export PYTHONPATH=/gxl-workspace/humming_h800_20261205/adaptive
    args=(--configs harness/winner.json)
    skip=65
  else
    unset PYTHONPATH
    skip=10
  fi
  /opt/nvidia/nsight-compute/2025.2.1/ncu --set source --section SourceCounters \
    --kernel-name-base function -k humming --launch-skip "$skip" --launch-count 1 \
    --graph-profiling node --import-source yes -o "$root/reports/source" \
    python -u harness/bench_humming.py "${args[@]}" --ncu --output results/unused.json > "$root/ncu.log" 2>&1
  PYTHONPATH=/opt/nvidia/nsight-compute/2025.2.1/extras/python \
    python harness/ncu_helpers/extract_stall_hotspots.py --run-dir "$root" \
    --report "$root/reports/source.ncu-rep" --tag "$variant"
done
