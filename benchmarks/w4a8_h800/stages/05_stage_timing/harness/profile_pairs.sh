#!/usr/bin/env bash
set -euo pipefail
cd /gxl-workspace/humming_stage_20261205
source /opt/sglang-cu130/bin/activate
export CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/gxl-workspace/humming_fixedtile_20261205/base HUMMING_CACHE_DIR=$PWD/cache HUMMING_LINEINFO=1 HUMMING_NCU_RANGE=1
for tag in retained probe_empty stage_total tma_ready raw_lds convert_issue mma_wait scale producer_free release tma_submit prologue epilogue tile_all; do
  root=profile/pairs_baseclock_${tag}
  test ! -e "$root"
  mkdir -p "$root/reports" "$root/harness" "$root/analysis"
  cp harness/bench_stage.py harness/"$tag".json "$root/harness/"
  /opt/nvidia/nsight-compute/2025.2.1/ncu --set none --metrics sm__cycles_elapsed.avg,sm__cycles_elapsed.avg.per_second --clock-control base --profile-from-start off --kernel-name regex:humming --launch-count 1 -o "$root/reports/full" python -u harness/bench_stage.py --ncu --configs harness/"$tag".json --output "$root/harness/metadata.json" > "$root/collect.log" 2>&1
  python harness/extract_ncu.py "$root" > "$root/extract.log"
  echo "Collected $tag"
done
