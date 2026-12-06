"""Reproduce the retained single-partial metadata experiment against its parent."""
import argparse
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile

PARENT = '98e91851ea8d0fc26e39859588ef0cd892e9dbc6'
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--work-dir', type=Path, required=True)
parser.add_argument('--rounds', type=int, default=15)
parser.add_argument('--nvrtc', default='/usr/local/cuda/lib64/libnvrtc.so')
parser.add_argument("--smoke", action="store_true", help="Check full-output correctness without timing.")
args = parser.parse_args()
args.work_dir.mkdir(parents=True, exist_ok=False)
baseline = args.work_dir / 'baseline'
baseline.mkdir()
archive = subprocess.check_output(['git', '-C', str(REPO), 'archive', PARENT, 'humming/include'])
with tarfile.open(fileobj=io.BytesIO(archive)) as data:
    data.extractall(baseline, filter='data')
tune = json.loads((HERE / 'tuning.json').read_text())
configs = [
    dict(name='single_control', include_root=str(baseline / 'humming/include'), tune=tune, nvrtc=args.nvrtc),
    dict(name='single_metadata', include_root=str(REPO / 'humming/include'), tune=tune, nvrtc=args.nvrtc),
]
config_path = args.work_dir / 'configs.json'
config_path.write_text(json.dumps(configs, indent=2))
command = [sys.executable, '-u', str(HERE / 'harness/bench_diagnostic.py'), '--configs', str(config_path),
           '--output', str(args.work_dir / 'paired.json'), '--mode', 'paired', '--rounds', str(args.rounds), '--require-bitwise']
if args.smoke:
    command.append('--smoke')
(args.work_dir / 'command.json').write_text(json.dumps(command, indent=2))
subprocess.run(command, check=True)
