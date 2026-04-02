#!/bin/bash

# Script para treinar e preparar modelo para produção
set -e

PYTHON=/home/zero/Vídeos/.venv/bin/python

echo "🚀 Iniciando treinamento do modelo para produção..."
echo "=================================================="

# Treinar o modelo com configuração otimizada
echo "📊 Treinando modelo (usando CPU)..."
$PYTHON pen.py \
    --epochs 50 \
    --batch-size 32 \
    --lr 0.001 \
    --save-prefix production_model \
    --device cpu \
    --grad-clip 1.0 \
    --weight-decay 0.01 \
    --optimizer adamw \
    --scheduler cosine \
    --monitor val_top1 \
    --early-stopping-patience 10

# Encontrar o melhor checkpoint
BEST_CKPT=$(ls -t production_model_best_*.pt 2>/dev/null | head -1)
if [ -z "$BEST_CKPT" ]; then
    BEST_CKPT="production_model_best_model.pt"
fi

echo ""
echo "✅ Modelo treinado: $BEST_CKPT"
echo ""

# Exportar para ONNX e TorchScript
echo "📦 Exportando modelo para produção..."
$PYTHON export_model.py \
    --checkpoint "$BEST_CKPT" \
    --output-prefix production_model_final \
    --opset 13

echo ""
echo "🎉 Modelo pronto para produção!"
echo "=================================================="
echo ""
echo "Arquivos gerados:"
echo "  - production_model_final.pt (TorchScript)"
echo "  - production_model_final.onnx (ONNX)"
echo ""
