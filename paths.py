"""Portable locations; optional overrides allow independent experiment runs."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get('AKG_DATA_DIR', ROOT / 'data')).expanduser().resolve()
RESULTS_DIR = Path(os.environ.get('AKG_RESULTS_DIR', ROOT / 'results')).expanduser().resolve()
REPORT_DIR = Path(os.environ.get('AKG_REPORT_DIR', ROOT / 'generated')).expanduser().resolve()
FIG_DIR = REPORT_DIR / 'figs'
