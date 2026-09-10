"""Download and verify the versioned data and original experiment artifacts."""
import argparse
import hashlib
import json
import shutil
import urllib.request
import zipfile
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
                    help='Zenodo applies to datasets; results always use GitHub')
    ap.add_argument('--local-assets', type=Path, help='Read all three release files from a local directory')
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
        if target.suffix == '.zip':
            manifest = json.loads((ROOT / 'results_manifest.json').read_text())
            with zipfile.ZipFile(target) as archive:
                expected = {entry['path'] for entry in manifest}
                if set(archive.namelist()) != expected:
                    raise RuntimeError('Unexpected archive members')
                for entry in manifest:
                    output = (dest / entry['path']).resolve()
                    if not output.is_relative_to(dest):
                        raise RuntimeError('Archive path escapes destination')
                    content = archive.read(entry['path'])
                    if len(content) != entry['bytes'] or hashlib.sha256(content).hexdigest() != entry['sha256']:
                        raise RuntimeError(f"Corrupt archive member: {entry['path']}")
                    if output.exists():
                        if sha256(output) == entry['sha256']:
                            continue
                        raise RuntimeError(f'{output} contains a different result; use another destination')
                    output.parent.mkdir(parents=True, exist_ok=True)
                    output.write_bytes(content)
            print('Verified and extracted', len(manifest), 'result files', flush=True)

if __name__ == '__main__':
    main()
