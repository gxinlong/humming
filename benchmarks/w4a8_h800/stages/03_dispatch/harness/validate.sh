#!/usr/bin/env bash
set -euo pipefail
cd /gxl-workspace/humming_fixedtile_20261205
source /opt/sglang-cu130/bin/activate
export CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$PWD/base HUMMING_CACHE_DIR=$PWD/cache
for seed in 20261204 20261205; do
  python -u harness/bench_humming.py --configs harness/final.json --seed "$seed" --require-bitwise --smoke --output results/seed_${seed}.json > results/seed_${seed}.log 2>&1
  echo "seed $seed passed"
done
python -u harness/bench_humming.py --configs harness/final.json --seed 20261205 --fixture harness/fixture_boundaries.json --require-bitwise --smoke --output results/boundaries.json > results/boundaries.log 2>&1
echo "boundary distribution passed"
/usr/local/cuda-12.9/bin/compute-sanitizer --tool memcheck --error-exitcode 99 --kernel-name kns=humming python -u harness/bench_humming.py --configs harness/final.json --fixture harness/fixture_boundaries.json --require-bitwise --smoke --output results/memcheck.json > results/memcheck.log 2>&1
echo "memcheck passed"
/usr/local/cuda-12.9/bin/compute-sanitizer --tool synccheck --num-cuda-barriers 1024 --error-exitcode 99 --kernel-name kns=humming python -u harness/bench_humming.py --configs harness/winner.json --reference /gxl-workspace/humming_h800_20261205/results/reference_20261203.pt --require-bitwise --smoke --output results/synccheck.json > results/synccheck.log 2>&1
echo "synccheck passed"
