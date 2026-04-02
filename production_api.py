#!/usr/bin/env python3
"""
Simple API para servir o modelo em produção.
Uso: python production_api.py
"""
import json
import sys
from pathlib import Path

try:
    import torch
except ImportError:
    print("ERROR: torch not installed. Install with: pip install torch")
    sys.exit(1)

try:
    from flask import Flask, request, jsonify
except ImportError:
    print("ERROR: flask not installed. Install with: pip install flask")
    sys.exit(1)

app = Flask(__name__)

# Load model
MODEL_PATH = Path(__file__).parent / "production_modelbest_model_ts.pt"

if not MODEL_PATH.exists():
    print(f"ERROR: Model not found at {MODEL_PATH}")
    sys.exit(1)

print(f"Loading model from {MODEL_PATH}...")
model = torch.jit.load(str(MODEL_PATH))
model.eval()
print("✅ Model loaded!")

# Load 60 gesture descriptions (from project)
GESTURES_DESC = {
    0: "Unknown",
    1: "Aponta o dedo indicador bem na cara",
    2: "Aponta com dois dedos (indicador + médio)",
    3: "Balança o dedo indicador de um lado pro outro lentamente",
    4: "Aponta pro lado com o polegar",
    5: "Aponta pro céu com o indicador",
    6: "Aponta pro chão com a mão aberta",
    7: "Levanta a palma aberta na frente do rosto",
    8: "Aponta com o mindinho esticado",
    9: "Levanta o braço inteiro pra cima",
    10: "Balança a mão de leve",
    # ... add more descriptions as needed
}

# Serve web UI
from flask import send_from_directory
WEB_DIR = Path(__file__).parent / 'web'

@app.route('/')
def index():
    """Serve a página principal da interface web"""
    return send_from_directory(str(WEB_DIR), 'index.html')

@app.route('/web/<path:path>')
def web_static(path):
    """Serve arquivos estáticos da pasta web/"""
    return send_from_directory(str(WEB_DIR), path)

@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({
        "status": "healthy",
        "model": "production_modelbest_model_ts",
        "ready": True
    })

@app.route('/predict', methods=['POST'])
def predict():
    """
    Predict next gesture from sequence.
    
    Request body:
    {
        "sequence": [56, 6, 1, 38, 60]
    }
    
    Response:
    {
        "success": true,
        "prediction": {
            "top1": 47,
            "top3": [47, 48, 2],
            "confidences": [0.83, 0.018, 0.009],
            "description": "..."
        }
    }
    """
    try:
        data = request.get_json()
        
        if not data or 'sequence' not in data:
            return jsonify({
                "success": False,
                "error": "Missing 'sequence' field in request body"
            }), 400
        
        sequence = data['sequence']
        
        # Validate input
        if not isinstance(sequence, list) or len(sequence) != 5:
            return jsonify({
                "success": False,
                "error": "Sequence must be a list of exactly 5 gesture IDs"
            }), 400
        
        if not all(isinstance(x, int) and 0 <= x <= 60 for x in sequence):
            return jsonify({
                "success": False,
                "error": "All gesture IDs must be integers between 0 and 60"
            }), 400
        
        # Convert to tensor and run inference
        with torch.no_grad():
            input_tensor = torch.tensor([sequence], dtype=torch.long)
            logits = model(input_tensor)
            
            # Get probabilities
            probs = torch.softmax(logits, dim=1)
            
            # Get top-6 predictions
            top_probs, top_indices = torch.topk(probs, 6, dim=1)
            
            top1_idx = int(top_indices[0, 0])
            top3_indices = [int(idx) for idx in top_indices[0, :3]]
            top3_probs = [float(p) for p in top_probs[0, :3]]
            
            return jsonify({
                "success": True,
                "prediction": {
                    "top1": top1_idx,
                    "top3": top3_indices,
                    "top6": [int(idx) for idx in top_indices[0, :6]],
                    "confidence_top1": float(top_probs[0, 0]),
                    "confidences_top3": top3_probs,
                    "description": GESTURES_DESC.get(top1_idx, f"Gesto #{top1_idx}")
                },
                "input_sequence": sequence
            })
    
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

@app.route('/batch_predict', methods=['POST'])
def batch_predict():
    """
    Predict multiple sequences at once.
    
    Request body:
    {
        "sequences": [
            [56, 6, 1, 38, 60],
            [1, 2, 3, 4, 5],
            ...
        ]
    }
    """
    try:
        data = request.get_json()
        
        if not data or 'sequences' not in data:
            return jsonify({"success": False, "error": "Missing 'sequences' field"}), 400
        
        sequences = data['sequences']
        
        if not isinstance(sequences, list) or len(sequences) == 0:
            return jsonify({"success": False, "error": "Sequences must be non-empty list"}), 400
        
        # Validate all sequences
        for seq in sequences:
            if not isinstance(seq, list) or len(seq) != 5:
                return jsonify({
                    "success": False,
                    "error": "Each sequence must have exactly 5 gesture IDs"
                }), 400
        
        # Batch inference
        with torch.no_grad():
            input_tensor = torch.tensor(sequences, dtype=torch.long)
            logits = model(input_tensor)
            probs = torch.softmax(logits, dim=1)
            
            results = []
            for i, (seq, prob) in enumerate(zip(sequences, probs)):
                top_probs, top_indices = torch.topk(prob, 3)
                results.append({
                    "sequence_idx": i,
                    "input": seq,
                    "top1": int(top_indices[0]),
                    "confidence": float(top_probs[0])
                })
            
            return jsonify({
                "success": True,
                "batch_size": len(sequences),
                "predictions": results
            })
    
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

@app.route('/info', methods=['GET'])
def info():
    """Get model information"""
    return jsonify({
        "model_name": "SimpleTransformerPredictor",
        "input_shape": [1, 5],
        "output_shape": [1, 60],
        "input_type": "torch.long",
        "output_type": "torch.float32",
        "num_classes": 60,
        "sequence_length": 5,
        "description": "Predicts next 'bronca' escalation gesture based on sequence of 5 previous gestures"
    })

if __name__ == '__main__':
    import logging
    
    # Setup logging
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    
    logger.info("Starting production API server...")
    logger.info(f"Model: {MODEL_PATH}")
    logger.info("Endpoints:")
    logger.info("  GET  /health           - Health check")
    logger.info("  GET  /info             - Model information")
    logger.info("  POST /predict          - Single sequence prediction")
    logger.info("  POST /batch_predict    - Batch predictions")
    
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)
