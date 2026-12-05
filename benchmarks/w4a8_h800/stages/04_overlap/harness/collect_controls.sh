#!/usr/bin/env bash
set -euo pipefail
cd /gxl-workspace/humming_dispatch_20261205
source /opt/sglang-cu130/bin/activate
export CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/gxl-workspace/humming_fixedtile_20261205/base HUMMING_CACHE_DIR=$PWD/cache HUMMING_LINEINFO=1 HUMMING_NCU_RANGE=1
for tag in dual_native dual_wait0 dual_reuse_all; do
 root=profile/${tag}_control
 mkdir -p "$root/reports" "$root/analysis" "$root/harness"
 cp harness/bench_humming.py harness/patch_diagnostic.py harness/${tag}.json "$root/harness/"
 /opt/nvidia/nsight-compute/2025.2.1/ncu --set full --section PmSampling --profile-from-start off --kernel-name regex:humming --launch-count 1 --import-source yes -o "$root/reports/full" python -u harness/bench_humming.py --ncu --configs harness/${tag}.json --output "$root/harness/full_metadata.json" > "$root/full.log" 2>&1
 python harness/extract_ncu.py "$root"
 /opt/nvidia/nsight-compute/2025.2.1/ncu --set source --section SourceCounters --profile-from-start off --kernel-name regex:humming --launch-count 1 --import-source yes -o "$root/reports/source" python -u harness/bench_humming.py --ncu --configs harness/${tag}.json --output "$root/harness/source_metadata.json" > "$root/source.log" 2>&1
 python harness/pc_dispatch.py ${tag}="$root/reports/source.ncu-rep" > "$root/analysis/pc_stdout.txt"
done
