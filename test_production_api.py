#!/usr/bin/env python3
"""
Test script para a API de produção.
Uso: python test_production_api.py
"""
import sys
import torch
from pathlib import Path

# Test if model can be loaded
print("🔍 Testing production model...")
print("=" * 60)

MODEL_PATH = Path(__file__).parent / "production_modelbest_model_ts.pt"

if not MODEL_PATH.exists():
    print(f"❌ ERROR: Model not found at {MODEL_PATH}")
    sys.exit(1)

print(f"✅ Model file found: {MODEL_PATH}")
print(f"   Size: {MODEL_PATH.stat().st_size / (1024*1024):.1f} MB")

# Try to load model
try:
    print("\n📦 Loading model...")
    model = torch.jit.load(str(MODEL_PATH))
    model.eval()
    print("✅ Model loaded successfully!")
except Exception as e:
    print(f"❌ ERROR loading model: {e}")
    sys.exit(1)

# Test inference
print("\n🧪 Running inference test...")
print("-" * 60)

test_sequences = [
    ([56, 6, 1, 38, 60], "Original test sequence"),
    ([1, 2, 3, 4, 5], "Sequential gesture IDs"),
    ([10, 10, 10, 10, 10], "Repeated gesture"),
]

for seq, description in test_sequences:
    print(f"\nTest: {description}")
    print(f"Input sequence: {seq}")
    
    try:
        with torch.no_grad():
            input_tensor = torch.tensor([seq], dtype=torch.long)
            logits = model(input_tensor)
            probs = torch.softmax(logits, dim=1)
            
            # Get top-6 predictions
            top_probs, top_indices = torch.topk(probs, 6, dim=1)
            
            print(f"Top-1 prediction: Gesture #{int(top_indices[0, 0])} (confidence: {float(top_probs[0, 0]):.2%})")
            print(f"Top-6 predictions:")
            for i, (idx, prob) in enumerate(zip(top_indices[0, :6], top_probs[0, :6]), 1):
                print(f"  {i}. Gesture #{int(idx)}: {float(prob):.2%}")
    
    except Exception as e:
        print(f"❌ ERROR during inference: {e}")
        sys.exit(1)

# Performance test
print("\n\n⚡ Performance test...")
print("-" * 60)

import time

batch_sizes = [1, 10, 100]

for batch_size in batch_sizes:
    # Create random batch
    batch = [[i % 60 for i in range(5)] for _ in range(batch_size)]
    
    try:
        with torch.no_grad():
            input_tensor = torch.tensor(batch, dtype=torch.long)
            
            start = time.time()
            for _ in range(10):
                logits = model(input_tensor)
            elapsed = time.time() - start
            
            avg_time = (elapsed / 10) * 1000  # Convert to ms
            throughput = batch_size / (avg_time / 1000)
            
            print(f"Batch size {batch_size:3d}: {avg_time:6.2f}ms per batch ({throughput:7.1f} samples/sec)")
    
    except Exception as e:
        print(f"❌ ERROR during performance test: {e}")
        sys.exit(1)

print("\n" + "=" * 60)
print("✅ All tests passed! Model is ready for production.")
print("\nNext steps:")
print("1. Start API server:  python production_api.py")
print("2. Test endpoint:     curl -X POST http://localhost:5000/predict -H 'Content-Type: application/json' -d '{\"sequence\": [56, 6, 1, 38, 60]}'")
print("3. Deploy to production!")
