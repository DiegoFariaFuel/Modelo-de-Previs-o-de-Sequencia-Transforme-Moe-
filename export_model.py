import argparse
import os
import torch
from modelo.ss import SimpleTransformerPredictor

parser = argparse.ArgumentParser(description='Export model to TorchScript / ONNX')
parser.add_argument('--checkpoint', '-c', default='best_model.pt', help='path to checkpoint (default: best_model.pt)')
parser.add_argument('--no-ts', action='store_true', help='skip TorchScript export')
parser.add_argument('--no-onnx', action='store_true', help='skip ONNX export')
parser.add_argument('--opset', type=int, default=13, help='ONNX opset version (default: 13)')
parser.add_argument('--output-prefix', default='best_model', help='prefix for output files (no extension)')
args = parser.parse_args()

CKPT_PATH = args.checkpoint
if not os.path.exists(CKPT_PATH):
    raise SystemExit(f"Checkpoint not found: {CKPT_PATH}")

# First, attempt to load as a TorchScript/script module (some runs save scripted modules)
script_mod = None
try:
    script_mod = torch.jit.load(CKPT_PATH)
    print(f"Loaded checkpoint as TorchScript module: {CKPT_PATH}")
except Exception:
    script_mod = None

state = None
ckpt = None
if script_mod is None:
    # Fallback: regular torch.load (state dict or wrapped checkpoint)
    ckpt = torch.load(CKPT_PATH, map_location='cpu')

    # Try common keys for state dict, fall back to checkpoint itself
    if isinstance(ckpt, dict):
        for key in ('model_state', 'model_state_dict', 'state_dict', 'state'):
            if key in ckpt:
                state = ckpt[key]
                print(f"Using checkpoint key: {key}")
                break

    # If ckpt itself looks like a state_dict (mapping -> tensors), use it 
    if state is None and isinstance(ckpt, dict) and all(isinstance(v, torch.Tensor) for v in ckpt.values()):
        state = ckpt
        print("Using checkpoint directly as state dict.")

    # If ckpt is an object with state_dict(), try that
    if state is None and hasattr(ckpt, 'state_dict'):
        try:
            state = ckpt.state_dict()
            print("Using checkpoint.state_dict()")
        except Exception:
            state = None

    if state is None:
        print("Warning: could not find obvious state dict in checkpoint, attempting to load as-is.")
        state = ckpt

example = torch.tensor([[1,2,3,4,5]], dtype=torch.long)

# If we loaded a TorchScript module directly, prefer that for export
if script_mod is not None:
    model_script = script_mod
    print('Using scripted module for export')
    model = None
else:
    # Attempt to infer d_model from state (embedding weight or pos_encoder)
    d_model = 64
    if isinstance(state, dict):
        if 'embedding.weight' in state:
            d_model = state['embedding.weight'].shape[1]
        elif 'pos_encoder' in state:
            try:
                d_model = state['pos_encoder'].shape[-1]
            except Exception:
                pass
    model = SimpleTransformerPredictor(seq_len=5, d_model=d_model, num_classes=60)
    try:
        model.load_state_dict(state)
        print("Model state loaded (strict=True).")
    except Exception as e1:
        try:
            model.load_state_dict(state, strict=False)
            print("Model state loaded with strict=False.")
        except Exception as e2:
            print("Failed to load state dict (strict True/False). Error:", e1, e2)
            raise
    model.eval()

OUT_TS = f"{args.output_prefix}_ts.pt"
OUT_ONNX = f"{args.output_prefix}.onnx"

# TorchScript export (try scripting first, then fallback to tracing)
if not args.no_ts:
    try:
        if script_mod is not None:
            # We already have a scripted module
            script_mod.save(OUT_TS)
            print(f'TorchScript loaded and saved: OK -> {OUT_TS}')
        else:
            ts = torch.jit.script(model)
            ts.save(OUT_TS)
            print(f'TorchScript (script) export: OK -> {OUT_TS}')
    except Exception as e1:
        try:
            if script_mod is not None:
                print('TorchScript available but script save failed, skipping trace.')
            else:
                ts = torch.jit.trace(model, example)
                ts.save(OUT_TS)
                print(f'TorchScript (trace) export: OK -> {OUT_TS}')
        except Exception as e2:
            print('TorchScript export: FAILED (script error:', e1, 'trace error:', e2, ')')
else:
    print('Skipping TorchScript export (--no-ts)')

# ONNX export
if not args.no_onnx:
    try:
        # If we were given a scripted module, try to export that directly
        if script_mod is not None:
            try:
                torch.onnx.export(script_mod, example, OUT_ONNX, input_names=['input'], output_names=['logits'], opset_version=args.opset, dynamic_axes={'input':{0:'batch'}})
                print(f'ONNX export from scripted module: OK -> {OUT_ONNX} (opset {args.opset})')
            except Exception as e:
                print(f'ONNX export from scripted module failed: {e}; will attempt state-dict based export if possible.')
                # fall through to state-dict path if available
                if not isinstance(state, dict):
                    raise
        # Replace RMSNorm with an ONNX-exportable composition before exporting
        class _ExportRMSNorm(torch.nn.Module):
            def __init__(self, weight=None, eps=1e-8):
                super().__init__()
                if weight is not None:
                    self.weight = torch.nn.Parameter(weight.clone().detach())
                else:
                    self.weight = None
                self.eps = float(eps)

            def forward(self, x):
                s = (x * x).mean(dim=-1, keepdim=True)
                denom = torch.sqrt(s + self.eps)
                y = x / denom
                if self.weight is not None:
                    w = self.weight.view(*(1,) * (y.dim() - 1), -1)
                    y = y * w
                return y

        def _replace_rmsnorm(mod):
            for name, child in list(mod.named_children()):
                if isinstance(child, torch.nn.RMSNorm):
                    wt = child.weight.detach() if hasattr(child, 'weight') and child.weight is not None else None
                    eps = child.eps if (hasattr(child, 'eps') and child.eps is not None) else 1e-8
                    mod._modules[name] = _ExportRMSNorm(wt, eps)
                else:
                    _replace_rmsnorm(child)

        import copy
        model_for_onnx = copy.deepcopy(model).to('cpu')
        _replace_rmsnorm(model_for_onnx)

        torch.onnx.export(model_for_onnx, example, OUT_ONNX, input_names=['input'], output_names=['logits'], opset_version=args.opset, dynamic_axes={'input':{0:'batch'}})
        print(f'ONNX export: OK -> {OUT_ONNX} (opset {args.opset})')
    except Exception as e:
        print(f'ONNX export: FAILED (opset={args.opset}):', e)
else:
    print('Skipping ONNX export (--no-onnx)')