import pytest
from tools import sweep_utils


def test_score_report_prefers_val_top3():
    rpt = {
        'val_topk': {'top1': 0.1, 'top3': 0.2, 'top6': 0.3},
        'real_topk': {'top1': 0.9, 'top3': 0.95, 'top6': 0.98}
    }
    score, src = sweep_utils.score_report(rpt, prefer_real=False)
    assert src == 'val_top3' and score == pytest.approx(0.2)


def test_score_report_prefer_real_optin():
    rpt = {
        'val_topk': {'top1': 0.1, 'top3': 0.2, 'top6': 0.3},
        'real_topk': {'top1': 0.9, 'top3': 0.95, 'top6': 0.98}
    }
    score, src = sweep_utils.score_report(rpt, prefer_real=True)
    assert src == 'real_top3' and score == pytest.approx(0.95)
