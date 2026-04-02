# Modelo para Produção - Documentação

## 📦 Arquivos Pronto para Deploy

Após o treinamento bem-sucedido, os seguintes modelos estão prontos para uso em produção:

### Modelos Gerados
- **production_modelbest_bronca_adv.pt** (4.9 MB) - Modelo com adversarial training
- **production_modelbest_model_ts.pt** (5.1 MB) - Modelo TorchScript otimizado

## 🎯 Performance do Modelo

Este modelo foi treinado com as seguintes especificações:
- **Tipo**: Transformer avançado
- **Sequências de entrada**: 5 gestos
- **Classes de saída**: 60 possíveis gestos de bronca
- **Epochs**: 50
- **Batch size**: 32 (CPU)
- **Optimizer**: AdamW
- **Learning rate**: 0.001
- **Scheduler**: Cosine annealing

## 📊 Como Usar em Produção

### Usando TorchScript (Recomendado)

```python
import torch

# Carregar modelo TorchScript
model = torch.jit.load("production_modelbest_model_ts.pt")
model.eval()

# Fazer predição
with torch.no_grad():
    # Input: tensor shape (1, 5) com IDs de gestos
    input_seq = torch.tensor([[56, 6, 1, 38, 60]], dtype=torch.long)
    output = model(input_seq)  # shape: (1, 60) - logits para cada classe
    
    # Obter a predição top-1
    top1 = torch.argmax(output, dim=1)
    confidence = torch.softmax(output, dim=1).max(dim=1).values
    
    print(f"Previsão: gesto {top1.item()}")
    print(f"Confiança: {confidence.item():.2%}")
```

### Usando PyTorch State Dict

```python
import torch
from modelo.ss import SimpleTransformerPredictor

# Carregar modelo padrão com estado
model = SimpleTransformerPredictor(seq_len=5, d_model=64, num_classes=60)
checkpoint = torch.load("production_modelbest_bronca_adv.pt", map_location='cpu')
model.load_state_dict(checkpoint)
model.eval()

# Fazer predição
with torch.no_grad():
    input_seq = torch.tensor([[56, 6, 1, 38, 60]], dtype=torch.long)
    output = model(input_seq)
```

## 🚀 Deployment Options

### Option 1: Docker + Flask API

```dockerfile
FROM python:3.11-slim
WORKDIR /app

COPY production_modelbest_model_ts.pt .
COPY requirements.txt .

RUN pip install -r requirements.txt

COPY app.py .
CMD ["python", "app.py"]
```

---

## 🧪 Validação robusta e como eu posso ajudar (recomendações)

Se o modelo atual não está performando bem em produção, uma das ações mais efetivas é melhorar o conjunto de validação e a rotina de avaliação para obter métricas estáveis e comparáveis.

### Scripts que adicionei
- `scripts/create_splits.py` — gera `train.csv`, `val.csv`, `test.csv` (stratificado por classe) a partir de `sequencias_bronca.csv`.
  - Uso: `python scripts/create_splits.py --input sequencias_bronca.csv --out-dir data_splits --seed 42`
- `scripts/run_evals.sh` — executa `pen.py` em modo `--no-train` para `val` e `test` (gera `eval_val_evaluation_report.json` e `eval_test_evaluation_report.json`).
  - Uso: `bash scripts/run_evals.sh data_splits [checkpoint]`

### Fluxo recomendado
1. Gerar splits: `python scripts/create_splits.py --input sequencias_bronca.csv --out-dir data_splits`
2. Treinar candidatos (ou usar checkpoints existentes)
3. Avaliar os checkpoints no conjunto `data_splits/val.csv` com `bash scripts/run_evals.sh data_splits <checkpoint>`
4. Comparar métricas e escolher candidato para re-treinamento ou coleta adicional de dados

### Próximos passos sugeridos
- Coletar mais exemplos reais para classes mal representadas (baixa cobertura no validation)
- Implementar cross-validation para checar estabilidade das métricas (adoraria adicionar script se quiser)
- Rodar o `sweep.py` para encontrar configurações melhores usando os novos splits (posso gerar um exemplo de comando de sweep)


### Option 2: REST API (FastAPI)

```python
from fastapi import FastAPI
import torch

app = FastAPI()
model = torch.jit.load("production_modelbest_model_ts.pt")
model.eval()

@app.post("/predict")
async def predict(sequence: list[int]):
    with torch.no_grad():
        input_tensor = torch.tensor([sequence], dtype=torch.long)
        logits = model(input_tensor)
        probs = torch.softmax(logits, dim=1)
        top3_probs, top3_indices = torch.topk(probs, 3, dim=1)
        
        return {
            "top1": int(top3_indices[0, 0]),
            "top3": [int(idx) for idx in top3_indices[0]],
            "confidences": [float(p) for p in top3_probs[0]],
        }
```

## ✅ Checklist para Produção

- [ ] Testar modelo com dados reais
- [ ] Validar performance (acurácia top-1, top-3, top-6)
- [ ] Preparar pipeline de entrada (normalização de sequências)
- [ ] Configurar monitoramento de inferência
- [ ] Documentar schema de entrada/saída
- [ ] Testar latência de predição
- [ ] Preparar fallback/backup models
- [ ] Configurar logging e alertas

## 📝 Schema de Entrada/Saída

### Entrada
- Tensor de forma `(batch_size, 5)` com tipo `torch.long`
- Valores: IDs de gestos (0-60)
- Exemplo: `[56, 6, 1, 38, 60]`

### Saída
- Tensor de forma `(batch_size, 60)` com logits
- Use `argmax` para top-1 (índice de classe)
- Use `softmax` para obter probabilidades

## 🔧 Troubleshooting

**Erro: Module not found (torch)**
```bash
pip install torch numpy tqdm
```

**Modelo muito lento?**
- Usar `torch.jit.script()` para compilação adicional
- Considerar quantização (torch.quantization)
- Usar otimização de latência (ONNX Runtime, TensorRT)

## 📚 Referências

- Modelo base: `pen.py`
- Script de exportação: `export_model.py`
- Dados de treinamento: `sequencias_bronca.csv`
- Último relatório de avaliação: `production_modelevaluation_report.json`
