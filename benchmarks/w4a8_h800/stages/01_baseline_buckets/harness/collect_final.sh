#!/usr/bin/env bash
set -euo pipefail
cd /gxl-workspace/humming_h800_20261205
source /opt/sglang-cu130/bin/activate
export CUDA_VISIBLE_DEVICES=0 HUMMING_LINEINFO=1 HUMMING_NCU_RANGE=1
export PYTHONPATH=/gxl-workspace/humming_h800_20261205/adaptive
export HUMMING_CACHE_DIR=/gxl-workspace/humming_h800_20261205/cache_final_ncu
for variant in final-full final-graph; do
  root=profile/$variant
  mkdir -p "$root/harness" "$root/reports" "$root/analysis"
  cp harness/bench_humming.py harness/winner*.json "$root/harness/"
  if [ "$variant" = final-full ]; then
    mode=node;skip=30;count=6;cfg=harness/winner.json
  else
    mode=graph;skip=5;count=1;cfg=harness/winner_concurrent.json
  fi
  /opt/nvidia/nsight-compute/2025.2.1/ncu --set full --section PmSampling \
    --profile-from-start off --launch-skip "$skip" --launch-count "$count" \
    --graph-profiling "$mode" --import-source yes -o "$root/reports/full" \
    python -u harness/bench_humming.py --configs "$cfg" --ncu --output results/unused.json > "$root/ncu.log" 2>&1
  if [ "$mode" = node ]; then
    python harness/analyze_all.py "$root" > "$root/analysis/stdout.json"
  fi
done
unset HUMMING_NCU_RANGE
bash harness/collect_source.sh
