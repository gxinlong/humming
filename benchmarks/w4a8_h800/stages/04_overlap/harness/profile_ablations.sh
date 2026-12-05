#!/usr/bin/env bash
set -euo pipefail
cd /gxl-workspace/humming_overlap_20261205
source /opt/sglang-cu130/bin/activate
export CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/gxl-workspace/humming_fixedtile_20261205/base HUMMING_CACHE_DIR=$PWD/cache HUMMING_LINEINFO=1 HUMMING_NCU_RANGE=1
for tag in ablate_convert ablate_promote ablate_both; do
 root=profile/${tag}_control
 mkdir -p "$root/reports" "$root/analysis" "$root/harness"
 cp harness/bench_ablation.py harness/patch_diagnostic.py harness/${tag}.json "$root/harness/"
 /opt/nvidia/nsight-compute/2025.2.1/ncu --set full --section PmSampling --profile-from-start off --kernel-name regex:humming --launch-count 1 --import-source yes -o "$root/reports/full" python -u harness/bench_ablation.py --ncu --configs harness/${tag}.json --output "$root/harness/full_metadata.json" > "$root/full.log" 2>&1
 python harness/extract_ncu.py "$root"
done
