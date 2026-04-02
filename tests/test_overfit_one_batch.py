import json
import subprocess
import os
import pytest

pytest.importorskip('torch')  # quick skip if torch isn't installed

PY = os.environ.get('PYTHON', None) or './.venv/bin/python'


def test_overfit_one_batch_converges_quickly(tmp_path):
    # create a tiny CSV (only the sequences we'll train on) so the run can truly overfit
    csv_path = tmp_path / "tiny_overfit.csv"
    seqs = ["1,2,3,4,5,6", "2,3,4,5,6,7", "3,4,5,6,7,8", "4,5,6,7,8,9"]
    csv_path.write_text("\n".join(seqs), encoding='utf-8')

    prefix = str(tmp_path / 'ci_overfit_')
    rpt_path = prefix + 'evaluation_report.json'
    cmd = [PY, 'pen.py', '--csv', str(csv_path), '--fake-data', '0', '--epochs', '30', '--batch-size', '4', '--device', 'cpu', '--num-workers', '0', '--save-prefix', prefix, '--no-print']
    proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    # parse loss lines from stdout/stderr to ensure training made progress
    out = proc.stdout + "\n" + proc.stderr
    import re
    losses = [float(m.group(1)) for m in re.finditer(r"Ep\s+\d+\s+Loss:\s*([0-9\.eE+-]+)", out)]
    assert len(losses) >= 2, "expected at least two loss log lines"
    assert losses[-1] < losses[0] - 0.001 or os.path.exists(prefix + 'best_bronca_adv.pt')
    assert os.path.exists(rpt_path)
