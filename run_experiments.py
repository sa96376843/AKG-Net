"""Run the 18 saved ChestMNIST configurations with Python on Windows or Linux."""
import argparse
import json
import subprocess
import sys
from paths import ROOT, RESULTS_DIR, DATA_DIR

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--group', choices=['all', 'main', 'revision'], default='all')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--force', action='store_true', help='Overwrite results by rerunning training')
    args = ap.parse_args()
    configs = json.loads((ROOT / 'experiment_configs.json').read_text())
    for cfg in configs:
        revision = cfg['name'].startswith('seed') or cfg['name'] in ['abl_cosnogcn', 'abl_randinit']
        if args.group == 'main' and revision or args.group == 'revision' and not revision:
            continue
        out = RESULTS_DIR / cfg['name']
        complete = all(out.with_name(out.name + suffix).exists() for suffix in ['.json', '.pt', '_preds.npz'])
        if complete and not args.force and not args.dry_run:
            print('SKIP', cfg['name'], '(all three outputs present)')
            continue
        cmd = [sys.executable, str(ROOT / 'train_chestmnist.py'), '--data', str(DATA_DIR / 'chestmnist.npz')]
        for key in ['variant', 'adj', 'subset', 'epochs', 'lr', 'batch', 'lambda_graph', 'seed']:
            cmd += ['--' + key.replace('_', '-'), str(cfg[key])]
        if cfg['rand_init']:
            cmd += ['--rand-init']
        cmd += ['--out', str(out)]
        print(subprocess.list2cmdline(cmd), flush=True)
        if not args.dry_run:
            subprocess.run(cmd, check=True, cwd=ROOT)

if __name__ == '__main__':
    main()
