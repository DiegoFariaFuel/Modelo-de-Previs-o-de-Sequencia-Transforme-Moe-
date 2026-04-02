#!/usr/bin/env python3
"""Run helper for the project: train -> export -> predict orchestration.

Usage examples:
  python run.py train --epochs 100 --batch-size 128
  python run.py export --checkpoint best_bronca_adv.pt --output-prefix final_model --opset 14
  python run.py full --train-args "--epochs 200 --batch-size 256" --export-args "--opset 14"
"""

from __future__ import annotations
import argparse
import subprocess
import sys
import shlex
import os
from datetime import datetime

PY = sys.executable
ROOT = os.path.dirname(__file__)


def ensure_exists(path: str, desc: str) -> None:
    """Exit with message if `path` does not exist."""
    if not os.path.exists(path):
        print(f"Required {desc} not found: {path}")
        sys.exit(1)


SCRIPTS = {
    'sweep': os.path.join(ROOT, 'sweep.py'),
    'train': os.path.join(ROOT, 'modelo', 'ss.py'),
    'resume': os.path.join(ROOT, 'resume_loop.py'),
    'export': os.path.join(ROOT, 'export_model.py'),
    'export-sweep-best': os.path.join(ROOT, 'export_sweep_best.py'),
    'monitor': os.path.join(ROOT, 'monitor_sweep.py'),
}


def validate_step_scripts(steps):
    for name, cmd in steps:
        if name in SCRIPTS:
            ensure_exists(SCRIPTS[name], f"script for step '{name}'")


# Logging helper
LOG_DIR = os.path.join(ROOT, 'logs', 'run')
os.makedirs(LOG_DIR, exist_ok=True)

def run_and_log(name: str, cmd: list) -> int:
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    out = os.path.join(LOG_DIR, f"{name}_{ts}.out.txt")
    err = os.path.join(LOG_DIR, f"{name}_{ts}.err.txt")
    print(f"Running {name}: {' '.join(cmd)}")
    print(f"  stdout -> {out}")
    print(f"  stderr -> {err}")
    with open(out, 'w', encoding='utf-8') as fo, open(err, 'w', encoding='utf-8') as fe:
        proc = subprocess.run(cmd, stdout=fo, stderr=fe)
    if proc.returncode == 0:
        print(f"Step {name} completed successfully.")
    else:
        print(f"Step {name} failed with exit {proc.returncode}.")
    return proc.returncode

parser = argparse.ArgumentParser(description='Orchestrate training, sweep, resume, export and monitoring')
sub = parser.add_subparsers(dest='cmd')

# Global convenience: force CPU-only for all subprocesses (propagates via env and --device)
parser.add_argument('--cpu', action='store_true', help='Force CPU-only execution (sets CUDA_VISIBLE_DEVICES="")')

p_train = sub.add_parser('train', help='Run training (via modelo/ss.py)')
p_train.add_argument('--train-args', default='', help='Additional args to pass to modelo/ss.py')
p_train.add_argument('--cpu', action='store_true', help='Force CPU-only execution (shorthand for main --cpu)')

p_sweep = sub.add_parser('sweep', help='Run a sweep (sweep.py)')
p_sweep.add_argument('--sweep-args', default='', help='Args to pass to sweep.py')
p_sweep.add_argument('--cpu', action='store_true', help='Force CPU-only execution (shorthand for main --cpu)')

p_resume = sub.add_parser('resume', help='Run resume loop (resume_loop.py)')
p_resume.add_argument('--resume-args', default='', help='Args to pass to resume_loop.py')
p_resume.add_argument('--cpu', action='store_true', help='Force CPU-only execution (shorthand for main --cpu)')

p_export = sub.add_parser('export', help='Export a trained model (export_model.py)')
p_export.add_argument('--checkpoint', '-c', default='best_model.pt')
p_export.add_argument('--output-prefix', default='best_model')
p_export.add_argument('--opset', type=int, default=14)
p_export.add_argument('--cpu', action='store_true', help='Force CPU-only execution (shorthand for main --cpu)')

p_export_sweep = sub.add_parser('export-sweep-best', help='Export best models from sweep (export_sweep_best.py)')
p_export_sweep.add_argument('--sweep-prefix', default='sweep_', help='Prefix for sweep artifacts')
p_export_sweep.add_argument('--cpu', action='store_true', help='Force CPU-only execution (shorthand for main --cpu)')

p_monitor = sub.add_parser('monitor', help='Run monitoring (monitor_sweep.py)')
p_monitor.add_argument('--monitor-args', default='', help='Args to pass to monitor_sweep.py')
p_monitor.add_argument('--cpu', action='store_true', help='Force CPU-only execution (shorthand for main --cpu)')

p_full = sub.add_parser('full', help='Full pipeline: sweep -> train -> resume -> export -> export-sweep-best -> monitor')
p_full.add_argument('--sweep-args', default='', help='Args for sweep step')
p_full.add_argument('--train-args', default='', help='Args for training step')
p_full.add_argument('--resume-args', default='', help='Args for resume loop step')
p_full.add_argument('--export-args', default='', help='Args for export step (e.g. "--opset 14")')
p_full.add_argument('--export-sweep-args', default='', help='Args for export-sweep-best step')
p_full.add_argument('--monitor-args', default='', help='Args for monitor step')
p_full.add_argument('--dry-run', action='store_true', help='Print commands instead of executing')
p_full.add_argument('--yes', action='store_true', help='Skip confirmation prompt and run')
# accept --cpu after the subcommand as shorthand for the global flag
p_full.add_argument('--cpu', action='store_true', help='Force CPU-only execution (shorthand for main --cpu)')

args = parser.parse_args()
if args.cmd is None:
    parser.print_help(); sys.exit(1)

# If user asked for CPU-only, make GPU invisible to subprocesses and inform the user.
if getattr(args, 'cpu', False):
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    print('Forcing CPU-only execution (CUDA_VISIBLE_DEVICES="")')

# Validate single-step commands early so we fail with a clear message
# instead of letting subprocess.run fail later with a less helpful error.
if args.cmd in ('train', 'sweep', 'resume', 'export', 'export-sweep-best', 'monitor'):
    validate_step_scripts([(args.cmd, None)])

if args.cmd == 'train':
    cmd = [PY, os.path.join(ROOT, 'modelo', 'ss.py')] + shlex.split(args.train_args)
    if getattr(args, 'cpu', False) and '--device' not in (args.train_args or ''):
        cmd += ['--device', 'cpu']
    rc = run_and_log('train', cmd)
    if rc != 0:
        raise subprocess.CalledProcessError(rc, cmd)

elif args.cmd == 'sweep':
    cmd = [PY, os.path.join(ROOT, 'sweep.py')] + shlex.split(args.sweep_args)
    if getattr(args, 'cpu', False) and '--device' not in (args.sweep_args or ''):
        cmd += ['--device', 'cpu']
    rc = run_and_log('sweep', cmd)
    if rc != 0:
        raise subprocess.CalledProcessError(rc, cmd)

elif args.cmd == 'resume':
    cmd = [PY, os.path.join(ROOT, 'resume_loop.py')] + shlex.split(args.resume_args)
    if getattr(args, 'cpu', False) and '--device' not in (args.resume_args or ''):
        cmd += ['--device', 'cpu']
    rc = run_and_log('resume', cmd)
    if rc != 0:
        raise subprocess.CalledProcessError(rc, cmd)

elif args.cmd == 'export':
    cmd = [PY, os.path.join(ROOT, 'export_model.py'), '--checkpoint', args.checkpoint, '--output-prefix', args.output_prefix, '--opset', str(args.opset)]
    rc = run_and_log('export', cmd)
    if rc != 0:
        raise subprocess.CalledProcessError(rc, cmd)

elif args.cmd == 'export-sweep-best':
    cmd = [PY, os.path.join(ROOT, 'export_sweep_best.py'), '--prefix', args.sweep_prefix] + shlex.split(args.export_sweep_args)
    rc = run_and_log('export-sweep-best', cmd)
    if rc != 0:
        raise subprocess.CalledProcessError(rc, cmd)

elif args.cmd == 'monitor':
    cmd = [PY, os.path.join(ROOT, 'monitor_sweep.py')] + shlex.split(args.monitor_args)
    rc = run_and_log('monitor', cmd)
    if rc != 0:
        raise subprocess.CalledProcessError(rc, cmd)

elif args.cmd == 'full':
    steps = [
        ('sweep', [PY, os.path.join(ROOT, 'sweep.py')] + shlex.split(args.sweep_args)),
        ('train', [PY, os.path.join(ROOT, 'modelo', 'ss.py')] + shlex.split(args.train_args)),
        ('resume', [PY, os.path.join(ROOT, 'resume_loop.py')] + shlex.split(args.resume_args)),
        ('export', [PY, os.path.join(ROOT, 'export_model.py')] + shlex.split(args.export_args)),
        ('export-sweep-best', [PY, os.path.join(ROOT, 'export_sweep_best.py')] + shlex.split(args.export_sweep_args)),
        ('monitor', [PY, os.path.join(ROOT, 'monitor_sweep.py')] + shlex.split(args.monitor_args)),
    ]

    # Filter out steps whose scripts are not present (warn and skip)
    def filter_available_steps(steps_list):
        available = []
        for name, cmd in steps_list:
            if not cmd:
                continue
            if name in SCRIPTS and not os.path.exists(SCRIPTS[name]):
                print(f"Skipping step '{name}' (script not found: {SCRIPTS[name]})")
                continue
            available.append((name, cmd))
        return available

    steps = filter_available_steps(steps)

    # If forcing CPU, ensure subcommands that accept device get "--device cpu" when not provided
    if getattr(args, 'cpu', False):
        new_steps = []
        for name, cmd in steps:
            joined = ' '.join(cmd)
            if ('pen.py' in joined or 'sweep.py' in joined or 'resume_loop.py' in joined) and '--device' not in joined:
                cmd = cmd + ['--device', 'cpu']
            new_steps.append((name, cmd))
        steps = new_steps

    # Print planned steps
    for name, cmd in steps:
        print('Step:', name)
        print('  Cmd:', ' '.join(cmd))

    if args.dry_run:
        print('Dry-run complete. No commands executed.')
        sys.exit(0)

    # Confirmation unless explicitly acknowledged
    if not args.yes:
        ans = input('Proceed with running the full pipeline? [y/N]: ').strip().lower()
        if ans != 'y':
            print('Aborted by user.')
            sys.exit(1)

    for name, cmd in steps:
        if not cmd:
            continue
        print('Running step:', name)
        try:
            rc = run_and_log(name, cmd)
            if rc != 0:
                print(f"Step {name} failed with exit {rc}")
                raise subprocess.CalledProcessError(rc, cmd)
        except subprocess.CalledProcessError as e:
            print(f"Step {name} failed with exit {e.returncode}")
            raise

print('Done.')
print('Done.')
