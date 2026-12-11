"""Download and verify the required official input datasets."""
import argparse
import hashlib
import json
import shutil
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-only', action='store_true')
    ap.add_argument('--source', choices=['github', 'zenodo'], default='github',
                    help='Choose GitHub release mirrors or the official Zenodo datasets')
    ap.add_argument('--local-assets', type=Path, help='Read the two dataset files from a local directory')
    ap.add_argument('--destination', type=Path, default=ROOT)
    args = ap.parse_args()
    dest = args.destination.resolve()
    for asset in json.loads((ROOT / 'assets_manifest.json').read_text()):
        if args.data_only and asset['filename'].endswith('.zip'):
            continue
        target = dest / asset['destination']
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists() or sha256(target) != asset['sha256']:
            if target.exists():
                raise RuntimeError(f'{target} differs from the release; move it before downloading')
            temp = target.with_suffix(target.suffix + '.part')
            if args.local_assets:
                shutil.copyfile(args.local_assets / asset['filename'], temp)
            else:
                url = asset.get('upstream_url', asset['url']) if args.source == 'zenodo' else asset['url']
                print('Downloading', asset['filename'], flush=True)
                request = urllib.request.Request(url, headers={'User-Agent': 'AKG-Net-reproducibility'})
                with urllib.request.urlopen(request, timeout=120) as response, temp.open('wb') as f:
                    shutil.copyfileobj(response, f)
            if temp.stat().st_size != asset['bytes'] or sha256(temp) != asset['sha256']:
                raise RuntimeError(f'Checksum mismatch: {temp}')
            temp.replace(target)
        print('Verified', target.name, flush=True)

if __name__ == '__main__':
    main()
