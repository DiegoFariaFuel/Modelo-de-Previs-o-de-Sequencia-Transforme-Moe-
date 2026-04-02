import json
import subprocess
import os
import pytest

pytest.importorskip('torch')  # skip when torch not available in the environment

PY = os.environ.get('PYTHON', None) or './.venv/bin/python'


def _run_pen_and_load(prefix: str, seed: int, tmp_csv_path=None):
    rpt = f"{prefix}evaluation_report.json"
    # prefer a tiny CSV when provided (otherwise fallback to default csv which is large)
    cmd = [PY, 'pen.py', '--fake-data', '0', '--epochs', '1', '--seed', str(seed), '--device', 'cpu', '--save-prefix', prefix, '--no-print']
    if tmp_csv_path:
        # insert after the script name so args align: [python, 'pen.py', '--csv', ...]
        cmd[2:2] = ['--csv', str(tmp_csv_path)]
    subprocess.run(cmd, check=True)
    assert os.path.exists(rpt)
    with open(rpt, 'r', encoding='utf-8') as f:
        return json.load(f)


def _normalize_report(r):
    # remove fields that are expected to vary between runs (filenames, prefixes, timestamps)
    r2 = dict(r)
    r2.pop('export', None)
    meta = dict(r2.get('meta', {}))
    meta.pop('timestamp', None)
    meta.pop('save_prefix', None)
    r2['meta'] = meta
    return r2


def test_split_is_deterministic_with_seed(tmp_path):
    # create a tiny CSV so the test is fast and deterministic
    csv_path = tmp_path / 'tiny_split.csv'
    csv_path.write_text('\n'.join(["1,2,3,4,5,6", "2,3,4,5,6,7", "3,4,5,6,7,8", "4,5,6,7,8,9"]), encoding='utf-8')

    # run pen.py twice with the same seed and assert reports (ignoring timestamps) are identical
    r1 = _run_pen_and_load('tmpdet1_', seed=12345, tmp_csv_path=csv_path)
    r2 = _run_pen_and_load('tmpdet2_', seed=12345, tmp_csv_path=csv_path)
    assert _normalize_report(r1) == _normalize_report(r2)
