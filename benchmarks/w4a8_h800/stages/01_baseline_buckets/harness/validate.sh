#!/usr/bin/env bash
set -euo pipefail
cd /gxl-workspace/humming_h800_20261205
source /opt/sglang-cu130/bin/activate
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH=/gxl-workspace/humming_h800_20261205/adaptive
export HUMMING_CACHE_DIR=/gxl-workspace/humming_h800_20261205/cache_adaptive_v2
for seed in 20261203 20261204 20261205; do
  python -u harness/bench_humming.py --configs harness/final.json --seed "$seed" \
    --output "results/validate_seed${seed}.json" --require-bitwise --smoke \
    > "results/validate_seed${seed}.log" 2>&1
done
for fixture in uniform boundaries; do
  python -u harness/bench_humming.py --configs harness/final.json --seed 20261205 \
    --fixture "harness/fixture_${fixture}.json" --output "results/validate_${fixture}.json" \
    --require-bitwise --smoke > "results/validate_${fixture}.log" 2>&1
done
/usr/local/cuda-12.9/bin/compute-sanitizer --tool memcheck --error-exitcode 99 \
  --kernel-name kns=humming python -u harness/bench_humming.py \
  --configs harness/final.json --fixture harness/fixture_boundaries.json \
  --require-bitwise --smoke --output results/memcheck.json > results/memcheck.log 2>&1
/usr/local/cuda-12.9/bin/compute-sanitizer --tool synccheck --num-cuda-barriers 1024 --error-exitcode 99 \
  --kernel-name kns=humming python -u harness/bench_humming.py \
  --configs harness/final.json --fixture harness/fixture_boundaries.json \
  --require-bitwise --smoke --output results/synccheck.json > results/synccheck.log 2>&1
