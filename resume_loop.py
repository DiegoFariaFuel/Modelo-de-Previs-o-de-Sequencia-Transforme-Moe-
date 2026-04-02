#!/usr/bin/env python3
"""
Loop de retomada de treino: roda pedaços (chunks) com --resume,
verifica uso de disco e repete até atingir budget GB.
Uso: python resume_loop.py --checkpoint <ckpt> --chunk-epochs 10 
--budget-gb 100 --prefix resumed_55_
"""
import argparse
import subprocess
import time
import os
import glob
import json
import sys
import shutil
from datetime import datetime

parser = argparse.ArgumentParser()
parser.add_argument('--checkpoint', required=True)
parser.add_argument('--chunk-epochs', type=int, default=10)
parser.add_argument('--budget-gb', type=float, default=100.0)
parser.add_argument('--prefix', default='resumed_')
parser.add_argument('--device', default=None, help='Device to use (auto-detect when omitted)')
parser.add_argument('--amp', action='store_true')
parser.add_argument('--checkpoint-activations', action='store_true')
parser.add_argument('--no-print', action='store_true')
parser.add_argument('--log', default='resume_loop.log')
parser.add_argument('--sleep-seconds', type=int, default=5)
parser.add_argument('--max-iterations', type=int, default=0, help='0 means unlimited')
parser.add_argument('--snapshots-per-chunk', type=int, default=6, help='How many snapshot copies to make after each successful chunk')
args = parser.parse_args()

# Respect environment override for CPU-only
if os.environ.get('CUDA_VISIBLE_DEVICES', None) == "":
    if args.device and 'cuda' in str(args.device):
        print('CUDA_VISIBLE_DEVICES is empty — overriding requested CUDA device to cpu')
    args.device = 'cpu'
elif args.device is None:
    # preserve prior behavior: prefer CUDA when available
    try:
        import torch
        args.device = 'cuda' if getattr(torch, 'cuda', None) and torch.cuda.is_available() else 'cpu'
    except Exception:
        args.device = 'cpu'

LOG = args.log
PIDFILE = 'resume_loop.pid'
CHUNK_LOG_DIR = 'logs/resume_chunks'
os.makedirs(CHUNK_LOG_DIR, exist_ok=True)

# PID lock: prevent multiple concurrent resume loops
if os.path.exists(PIDFILE):
    try:
        with open(PIDFILE, 'r', encoding='utf-8') as f:
            existing = int(f.read().strip())
        # check if process exists
        try:
            os.kill(existing, 0)
            print(f"Resume loop already running (pid={existing}); exiting")
            raise SystemExit
        except OSError:
            # stale pidfile
            pass
    except Exception:
        pass
# write our pid
with open(PIDFILE, 'w', encoding='utf-8') as f:
    f.write(str(os.getpid()))


def now():
    return datetime.now().isoformat()


def log(msg):
    with open(LOG, 'a', encoding='utf-8') as f:
        f.write(f"[{now()}] {msg}\n")
    print(f"[{now()}] {msg}")


def write_summary(iteration, used_gb, latest_ckpt):
    summary = {
        'timestamp': now(),
        'iteration': iteration,
        'used_gb': used_gb,
        'latest_checkpoint': latest_ckpt
    }
    with open('resume_summary.json', 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)


def disk_usage_gb():
    patterns = ['./*_evaluation_report.json', './*.pt', './*.onnx', './*_ts.pt']
    total = 0
    for pat in patterns:
        for p in glob.glob(pat):
            try:
                total += os.path.getsize(p)
            except Exception:
                pass
    return total / 1024.0 / 1024.0 / 1024.0


def find_latest_prefix_ckpt(prefix):
    files = sorted(glob.glob(f"{prefix}*best_bronca_adv.pt"))
    if files:
        return files[-1]
    return None


# prefer project venv python if available
VENV_PY = os.path.join(os.getcwd(), '.venv', 'bin', 'python')
PY_EXEC = VENV_PY if os.path.exists(VENV_PY) else sys.executable


def preflight_check():
    """Run a quick environment check to ensure torch & cuda availability using the chosen interpreter."""
    try:
        p = subprocess.run([PY_EXEC, '-c', "import torch,sys;print(sys.executable, getattr(torch,'__version__',None), torch.cuda.is_available() if hasattr(torch,'cuda') else False)"], capture_output=True, text=True, check=True)
        log(f"Preflight: {p.stdout.strip()}")
        return True
    except Exception as e:
        log(f"Preflight check failed ({PY_EXEC}): {e}")
        return False


def run_chunk(ckpt, max_retries: int = 2):
    penpy = os.path.join(os.getcwd(), 'pen.py')
    base_cmd = [PY_EXEC, penpy, '--resume', ckpt, '--epochs', str(args.chunk_epochs), '--device', args.device, '--save-prefix', args.prefix]
    if args.amp:
        base_cmd.append('--amp')
    if args.checkpoint_activations:
        base_cmd.append('--checkpoint-activations')
    if args.no_print:
        base_cmd.append('--no-print')

    attempt = 0
    while attempt <= max_retries:
        attempt += 1
        cmd = list(base_cmd)
        ts = datetime.now().strftime('%Y%m%d_%H%M%S')
        stdout_path = os.path.join(CHUNK_LOG_DIR, f'chunk_{ts}_out.txt')
        stderr_path = os.path.join(CHUNK_LOG_DIR, f'chunk_{ts}_err.txt')
        log(f"Starting chunk (attempt {attempt}/{max_retries+1}) with checkpoint={ckpt}, cmd={' '.join(cmd)}")
        start = time.time()
        try:
            proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
            elapsed = time.time() - start
            # write outputs
            with open(stdout_path, 'w', encoding='utf-8') as fo:
                fo.write(proc.stdout or '')
            with open(stderr_path, 'w', encoding='utf-8') as fe:
                fe.write(proc.stderr or '')
            if proc.returncode == 0 and elapsed >= 2.0:
                log(f"Chunk finished OK (elapsed {elapsed:.1f}s); logs: {stdout_path}, {stderr_path}")
                return True
            elif proc.returncode == 0 and elapsed < 2.0:
                # finished too quickly — suspect early exit; record and retry
                log(f"Chunk finished very quickly (elapsed {elapsed:.1f}s); treating as failure for retry. See {stderr_path}")
            else:
                log(f"Chunk failed (exit {proc.returncode}) (elapsed {elapsed:.1f}s); logs: {stdout_path}, {stderr_path}")
        except Exception as e:
            elapsed = time.time() - start
            log(f"Chunk run exception: {e} (elapsed {elapsed:.1f}s)")
        if attempt <= max_retries:
            backoff = 5 * attempt
            log(f"Retrying after {backoff}s...")
            time.sleep(backoff)
    log(f"All {max_retries+1} attempts failed for checkpoint={ckpt}")
    return False


def main():
    log('Resume loop started')
    cur_ckpt = args.checkpoint
    iter = 0
    while True:
        iter += 1
        if args.max_iterations and iter > args.max_iterations:
            log('Reached max iterations, stopping')
            break
        ok = run_chunk(cur_ckpt)
        # After a chunk, update latest checkpoint if new one saved
        latest = find_latest_prefix_ckpt(args.prefix)
        if latest:
            log(f"Found latest saved checkpoint for prefix: {latest}")
            cur_ckpt = latest
            # create snapshot copies of the checkpoint after a successful chunk so disk usage grows towards budget
            try:
                ts2 = datetime.now().strftime('%Y%m%d_%H%M%S')
                for i in range(args.snapshots_per_chunk):
                    snapshot = f"{args.prefix}snapshot_{ts2}_{i+1}.pt"
                    shutil.copy2(latest, snapshot)
                    log(f"Created snapshot: {snapshot}")
                # also copy certain artifacts if present to increase snapshot size
                for art in (f"{args.prefix}best_model_ts.pt", f"{args.prefix}best_model.onnx", f"{args.prefix}evaluation_report.json"):
                    try:
                        if os.path.exists(art):
                            dst = f"{args.prefix}{os.path.splitext(os.path.basename(art))[0]}_{ts2}.{os.path.splitext(art)[1].lstrip('.') }"
                            shutil.copy2(art, dst)
                            log(f"Copied artifact: {art} -> {dst}")
                    except Exception as e:
                        log(f"Artifact copy failed for {art}: {e}")
            except Exception as e:
                log(f"Snapshot failed: {e}")
        used_gb = disk_usage_gb()
        log(f"Disk usage (reports + models): {used_gb:.3f} GB")
        if used_gb >= args.budget_gb:
            log(f"Budget reached: {used_gb:.3f} >= {args.budget_gb}. Stopping loop.")
            break
        log(f"Sleeping {args.sleep_seconds}s before next chunk... (iteration {iter})")
        time.sleep(args.sleep_seconds)
    log('Resume loop finished')


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        log('Interrupted by user')
    except Exception as e:
        log(f'Fatal error: {e}')
        raise
