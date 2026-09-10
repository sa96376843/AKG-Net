"""Verify original dataset/result hashes, saved metrics, and checkpoint inference."""
import json
import numpy as np
import torch
from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score, f1_score, hamming_loss
from download_assets import sha256
from paths import ROOT, DATA_DIR, RESULTS_DIR
from models import AKGNet

def close(actual, expected, name, atol=1e-7):
    if not np.allclose(actual, expected, rtol=1e-5, atol=atol, equal_nan=True):
        raise AssertionError(f'{name}: recomputed {actual}, saved {expected}')

def main():
    torch.set_num_threads(2)
    for a in json.loads((ROOT / 'assets_manifest.json').read_text()):
        if a['filename'].endswith('.npz'):
            path = DATA_DIR / a['filename']
            assert path.stat().st_size == a['bytes'] and sha256(path) == a['sha256'], path
    manifest = json.loads((ROOT / 'results_manifest.json').read_text())
    for a in manifest:
        path = RESULTS_DIR / a['path'].split('/')[-1]
        assert path.stat().st_size == a['bytes'] and sha256(path) == a['sha256'], path
    print('PASS: 2 official datasets and 56 original result artifacts', flush=True)
    with np.load(DATA_DIR / 'chestmnist.npz', allow_pickle=False) as d:
        labels = d['test_labels']
        x = torch.from_numpy(d['test_images'][:16]).unsqueeze(1).float() / 255.0
    configs = json.loads((ROOT / 'experiment_configs.json').read_text())
    for cfg in configs:
        name = cfg['name']
        saved = json.loads((RESULTS_DIR / (name + '.json')).read_text())
        with np.load(RESULTS_DIR / (name + '_preds.npz'), allow_pickle=False) as pred:
            p, t = pred['probs'], pred['trues']
            assert np.array_equal(t, labels), name + ': test label order'
            # Preserve the recorded float64 threshold at borderline float32 scores.
            hard = p.astype(np.float64) > saved['threshold']
            aucs = [roc_auc_score(t[:, c], p[:, c]) for c in range(14)]
            computed = {'macro_auc': float(np.mean(aucs)),
                        'micro_auc': roc_auc_score(t, p, average='micro'),
                        'mAP': average_precision_score(t, p, average='macro'),
                        'exact_match_acc': accuracy_score(t, hard),
                        'hamming_loss': hamming_loss(t, hard),
                        'f1_micro': f1_score(t, hard, average='micro', zero_division=0),
                        'f1_macro': f1_score(t, hard, average='macro', zero_division=0)}
            for key, value in computed.items():
                close(value, saved['test'][key], name + '/' + key)
            close(aucs, saved['test']['per_class_auc'], name + '/per_class_auc')
            state = torch.load(RESULTS_DIR / (name + '.pt'), map_location='cpu', weights_only=True)
            model = AKGNet(state['knowledge.A'], variant=cfg['variant'])
            model.load_state_dict(state)
            model.eval()
            with torch.no_grad():
                actual = torch.sigmoid(model(x)).numpy()
            close(actual, p[:16], name + '/checkpoint_predictions', atol=2e-5)
        print('PASS:', name, 'metrics and checkpoint predictions', flush=True)
    transfer = json.loads((RESULTS_DIR / 'transfer_pneumonia.json').read_text())
    with np.load(DATA_DIR / 'pneumoniamnist.npz', allow_pickle=False) as d:
        expected_t = d['test_labels'].ravel()
    with np.load(RESULTS_DIR / 'transfer_preds.npz', allow_pickle=False) as p:
        t = p['T']
        assert np.array_equal(t, expected_t)
        for key, name in [('Pb', 'probe_baseline_backbone'), ('Pa', 'probe_akg_backbone')]:
            probs = p[key]
            calc = {'auc': roc_auc_score(t, probs), 'acc': accuracy_score(t, probs > .5),
                    'f1': f1_score(t, probs > .5)}
            for metric, value in calc.items():
                close(value, transfer[name][metric], name + '/' + metric)
    print('PASS: both transfer probes; all checks passed', flush=True)

if __name__ == '__main__':
    main()
