"""Pequenas utilidades reaproveitáveis para o `sweep.py`.
Fornece uma função pura para computar score a partir de um relatório de avaliação.
"""
from typing import Any, Dict, Optional, Tuple


def score_report(report: Dict[str, Any], prefer_real: bool = False) -> Tuple[Optional[float], Optional[str]]:
    """Return (score, score_source) given a pen.py evaluation `report`.

    Behavior mirrors the logic previously embedded in `sweep.py`:
    - prefer validation (`val_top3`) by default when available
    - allow opting-in to `real_top3` via `prefer_real`
    - return (None, None) when no usable metric is found
    """
    score = None
    score_source = None

    if not prefer_real and 'val_topk' in report and report['val_topk'] and report['val_topk'].get('top3') is not None:
        score = report['val_topk']['top3']
        score_source = 'val_top3'
    elif prefer_real and 'real_topk' in report and report['real_topk'] and report['real_topk'].get('top3') is not None:
        score = report['real_topk']['top3']
        score_source = 'real_top3'
    elif 'val_topk' in report and report['val_topk'] and report['val_topk'].get('top3') is not None:
        score = report['val_topk']['top3']
        score_source = 'val_top3'
    elif 'real_topk' in report and report['real_topk'] and report['real_topk'].get('top3') is not None:
        score = report['real_topk']['top3']
        score_source = 'real_top3'

    return score, score_source
