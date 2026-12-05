#!/usr/bin/env bash
set -u
cd /gxl-workspace/humming_h800_20261205
source /opt/sglang-cu130/bin/activate
for variant in original candidate; do
  if [ "$variant" = original ]; then
    pkg=release020;cfg=harness/baseline_only.json
  else
    pkg=adaptive;cfg=harness/winner_concurrent.json
  fi
  CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/gxl-workspace/humming_h800_20261205/$pkg \
    HUMMING_CACHE_DIR=/gxl-workspace/humming_h800_20261205/cache_sync_$variant \
    /usr/local/cuda-12.9/bin/compute-sanitizer --tool synccheck --num-cuda-barriers 1024 \
    --error-exitcode 99 --kernel-name kns=humming \
    python -u harness/bench_humming.py --configs "$cfg" --reference results/reference_20261203.pt \
    --require-bitwise --smoke --output results/synccheck_${variant}.json \
    > results/synccheck_${variant}.log 2>&1
  echo "$variant exit=$?"
done
