#!/usr/bin/env python3
import argparse
import itertools
import json
import subprocess
import sys
import os
from datetime import datetime
import shutil
import random
from tools.sweep_utils import score_report

# CLI arguments
parser = argparse.ArgumentParser(description='Run hyperparameter sweep for pen.py')
parser.add_argument('--prefix', default='sweep', help='prefix for output files (no trailing underscore)')
parser.add_argument('--ddp-procs', type=int, default=0, help='If >0, run each combo using torchrun with this many processes (one per GPU)')
parser.add_argument('--device', default=None, help='device to pass to pen.py (cpu|cuda)')
parser.add_argument('--epochs', type=int, default=50, help='number of epochs to pass to pen.py (default: 50)')
parser.add_argument('--limit', type=int, default=0, help='limit the number of combos to run (0 = all)')
parser.add_argument('--random', action='store_true', help='Sample combos randomly when --limit is set')
parser.add_argument('--budget-gb', type=float, default=0.0, help='Storage budget in GB for sweep artifacts (0 = ignore)')
parser.add_argument('--keep-top', type=int, default=100, help='Keep full model artifacts for top-K combos by score')
# Safety: prefer validation metrics for automated sweeps by default. Use --prefer-real to opt in to scoring by real_topk.
parser.add_argument('--prefer-real', action='store_true', help='Allow sweep to score by real_topk when available (opt-in; default: prefer validation metrics)')
args = parser.parse_args()

# Grid reduzido (expandido com hyperparams para otimização)
grid = { 
    'd_model':      [64, 96, 128, 160, 192, 256],     # 6
    'nhead':        [2, 4, 8],                        # 3
    'num_layers':   [2, 3, 4, 5, 6],                  # 5

    'lr':           [1e-4, 2e-4, 3e-4, 5e-4, 8e-4,
                      1e-3, 1.5e-3, 2e-3],            # 8
    'batch_size':   [64, 128, 256, 512],              # 4
    'weight_decay': [0.0, 1e-5, 5e-5, 1e-4, 5e-4],    # 5

    'dropout':      [0.0, 0.05, 0.1, 0.15, 0.2, 0.3], # 6
    'grad_clip':    [0.0, 0.5, 1.0],                  # 3

    'optimizer':    ['adam', 'adamw'],                # 2
    'scheduler':    ['none', 'cosine'],               # 2
}


# Derived combos
keys = list(grid.keys())
combos = list(itertools.product(*(grid[k] for k in keys)))
# Optional limit / random sampling
if args.limit and args.limit > 0:
    if args.random:
        import random as _r
        combos = _r.sample(combos, min(args.limit, len(combos)))
    else:
        combos = combos[:args.limit]

OUT_DIR = '.'
RESULTS = []

for idx, combo in enumerate(combos, start=1):
    # Budget check: if budget-gb specified, compute current usage and estimate whether we can continue
    if args.budget_gb and args.budget_gb > 0:
        # compute current total size of artifacts (reports + models)
        cur_total = 0
        for p in os.listdir(OUT_DIR):
            if p.endswith('_evaluation_report.json') or p.endswith('.pt') or p.endswith('.onnx') or p.endswith('_ts.pt'):
                try:
                    cur_total += os.path.getsize(os.path.join(OUT_DIR, p))
                except Exception:
                    pass
        cur_gb = cur_total / 1024.0 / 1024.0 / 1024.0
        # estimate per-combo full artifact size (MiB) -- conservative default 4.0 MiB
        avg_per_combo_mib = 3.286
        avg_per_combo_gb = avg_per_combo_mib / 1024.0
        remaining_gb = args.budget_gb - cur_gb
        # if remaining_gb less than one avg_per_combo, stop
        if remaining_gb < avg_per_combo_gb:
            print(f"Storage budget reached or insufficient remaining space (used {cur_gb:.2f}GB / budget {args.budget_gb}GB). Stopping sweep at combo {idx-1}.")
            break
        else:
            est_remaining = int(remaining_gb // avg_per_combo_gb)
            print(f"Storage check: used {cur_gb:.2f}GB / {args.budget_gb}GB; est combos remaining (full-artefact): {est_remaining}")

    combo_d = dict(zip(keys, combo))
    d_model = combo_d['d_model']
    nhead = combo_d['nhead']
    num_layers = combo_d['num_layers']
    lr = combo_d['lr']
    batch_size = combo_d['batch_size']
    base = args.prefix.rstrip('_') if args.prefix else 'sweep'
    prefix = f'{base}_{idx}_'
    # Build pen.py args
    pen_args = [
        '--epochs', str(args.epochs),
        '--no-print',
        '--save-prefix', prefix,
        '--fake-data', '3000'
    ]
    # add combo params
    for k, v in zip(keys, combo):
        pen_args += [f'--{k.replace("_","-")}', str(v)]
    if args.device:
        pen_args += ['--device', args.device]

    if args.ddp_procs and args.ddp_procs > 0:
        # Prefer the venv's torchrun if present, then any torchrun on PATH, otherwise fall back to
        # invoking the distributed runner via the current Python interpreter (sys.executable).
        venv_torchrun = os.path.join(os.path.dirname(sys.executable), 'torchrun')
        if os.path.exists(venv_torchrun):
            cmd = [venv_torchrun, '--nproc_per_node', str(args.ddp_procs), 'pen.py'] + pen_args
        elif shutil.which('torchrun'):
            cmd = ['torchrun', '--nproc_per_node', str(args.ddp_procs), 'pen.py'] + pen_args
        else:
            cmd = [sys.executable, '-m', 'torch.distributed.run', '--nproc_per_node', str(args.ddp_procs), 'pen.py'] + pen_args
    else:
        cmd = [sys.executable, 'pen.py'] + pen_args

    print(f"[{datetime.now().isoformat()}] Running combo {idx}/{len(combos)}: d_model={d_model} nhead={nhead} num_layers={num_layers} lr={lr} batch={batch_size}")
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        print(f"Run failed for combo {idx}: {e}")
        RESULTS.append({'idx': idx, 'combo': dict(zip(keys, combo)), 'status': 'failed'})
        continue

    report_path = os.path.join(OUT_DIR, f'{prefix}evaluation_report.json')
    if not os.path.exists(report_path):
        print(f"Report not found for combo {idx} (expected {report_path})")
        RESULTS.append({'idx': idx, 'combo': dict(zip(keys, combo)), 'status': 'no_report'})
        continue

    with open(report_path, 'r', encoding='utf-8') as f:
        report = json.load(f)

    # Scoring delegated to a pure helper for testability and reuse.
    score, score_source = score_report(report, prefer_real=args.prefer_real)

    entry = {'idx': idx, 'combo': dict(zip(keys, combo)), 'status': 'ok', 'score': score, 'score_source': score_source, 'report': report_path}
    RESULTS.append(entry)

    # Retention policy: keep all reports, but only keep full model artifacts for top-K (to stay within budget)
    # Find artifacts produced for this prefix (pt/onnx/torchscript)
    pattern_prefix = os.path.join(OUT_DIR, f'{prefix}')
    artifacts = [f for f in os.listdir(OUT_DIR) if f.startswith(prefix) and (f.endswith('.pt') or f.endswith('.onnx') or f.endswith('.pt') or f.endswith('_ts.pt'))]

    # Insert into saved list and prune to keep only top K artifacts on disk
    if score is not None:
        # keep a running list of (score, prefix)
        if 'SAVED_ARTIFACTS' not in globals():
            SAVED_ARTIFACTS = []  # list of (score, prefix, report)
        SAVED_ARTIFACTS.append((score, prefix, report_path))
        # sort descending by score
        SAVED_ARTIFACTS.sort(key=lambda x: (x[0] is not None, x[0]), reverse=True)
        # determine items to keep
        to_keep = set(p for _, p, _ in SAVED_ARTIFACTS[:args.keep_top])
        # for artifacts not in to_keep, remove model files but preserve report
        for s, pfx, rpt in SAVED_ARTIFACTS[args.keep_top:]:
            # delete model files for pfx
            for f in os.listdir(OUT_DIR):
                if f.startswith(pfx) and (f.endswith('.pt') or f.endswith('.onnx') or f.endswith('_ts.pt')):
                    try:
                        os.remove(os.path.join(OUT_DIR, f))
                    except Exception:
                        pass
        # also trim the saved list to avoid growth
        SAVED_ARTIFACTS = SAVED_ARTIFACTS[:max(len(SAVED_ARTIFACTS), args.keep_top)]
    else:
        # No score -> delete model artifacts for this run to conserve space
        for f in artifacts:
            try:
                os.remove(os.path.join(OUT_DIR, f))
            except Exception:
                pass

# Save sweep results
sweep_path = os.path.join(OUT_DIR, 'sweep_report.json')
with open(sweep_path, 'w', encoding='utf-8') as f:
    json.dump({'results': RESULTS}, f, indent=2, ensure_ascii=False)

# Print top 3
ok_results = [r for r in RESULTS if r.get('status') == 'ok' and r.get('score') is not None]
ok_sorted = sorted(ok_results, key=lambda r: r['score'], reverse=True)
print('\nSweep finished. Top results:')
for r in ok_sorted[:3]:
    print(f"Idx {r['idx']}: combo={r['combo']} {r['score_source']}={r['score']} report={r['report']}")

print(f"Full sweep report saved to {sweep_path}")
print('If you want, I can retrain the best candidate for a long run now.')
