#!/usr/bin/env bash
set -euo pipefail
cd /gxl-workspace/humming_fixedtile_20261205
source /opt/sglang-cu130/bin/activate
export CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$PWD/base HUMMING_CACHE_DIR=$PWD/cache
export HUMMING_NCU_RANGE=1 HUMMING_LINEINFO=1
for variant in final_verified base_verified; do
  if [ "$variant" = final_verified ]; then cfg=harness/winner.json; else cfg=harness/base_p40.json; fi
  root=profile/$variant
  mkdir -p "$root/reports" "$root/analysis" "$root/harness"
  cp harness/bench_humming.py "$cfg" "$root/harness/"
  /opt/nvidia/nsight-compute/2025.2.1/ncu --set full --section PmSampling --profile-from-start off --kernel-name regex:humming --launch-count 1 --import-source yes -o "$root/reports/full" python -u harness/bench_humming.py --ncu --configs "$cfg" --output results/unused.json > "$root/ncu.log" 2>&1
  python harness/extract_ncu.py "$root"
  python harness/analyze_all.py "$root" > "$root/analyze.log"
done
