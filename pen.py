#!/usr/bin/env python3
"""
Sistema de escalada de bronca do "velho" (1–60) com análise de sentimento complexa
e previsão via Transformer avançado (com MoE, GQA e contexto longo).
Versão refinada com modularidade, type hints, docstrings e handling de erros.
"""

from __future__ import annotations

import random
import argparse
import os
import json
from typing import List, Dict, Any, Optional, Tuple, TYPE_CHECKING
import logging
from pathlib import Path
from enum import Enum
import signal
from datetime import datetime
import math
from contextlib import nullcontext
# Optional performance features
try:
    from torch.utils.checkpoint import checkpoint as torch_checkpoint
except Exception:
    torch_checkpoint = None

# flash_attn is an optional runtime dependency and may not be available in all environments.
# Import it dynamically so static analyzers (e.g. pylance) don't flag the module as missing,
# and provide a safe fallback when it's not installed.
try:
    import importlib
    _flash_attn_mod = importlib.import_module('flash_attn')
    flash_attn_func = getattr(_flash_attn_mod, 'flash_attn_func')
    FLASH_ATTENTION_AVAILABLE = True
except Exception:
    # No flash_attn available; set a placeholder and fall back to PyTorch implementation at runtime.
    flash_attn_func = None  # type: ignore
    FLASH_ATTENTION_AVAILABLE = False

# ─── Dependências opcionais ────────────────────────────────────────────────
try:
    import pandas as pd
except ImportError:
    pd = None  # type: ignore

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import TensorDataset, DataLoader
except ImportError:
    torch = nn = None  # type: ignore

if TYPE_CHECKING:
    from torch import Tensor

# Configurar logging com opção de arquivo
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


class LogLevel(Enum):
    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"


# Fixar sementes para reproducibilidade
SEED = 42
random.seed(SEED)
if np is not None:
    np.random.seed(SEED)
if torch is not None:
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# =============================================================================
#                  ANÁLISE DE SENTIMENTO COMPLEXA
# =============================================================================

def analisar_sentimento_complexo(fala: str, nivel: int) -> Dict[str, Any]:
    """
    Realiza análise de sentimento complexa baseada em palavras-chave ponderadas,
    dimensões PAD e emoções de Plutchik. Adiciona nuances para níveis altos.
    """
    fala_lower = fala.lower()

    POSITIVAS: Dict[str, float] = {'paz': 1.0, 'bom': 0.8, 'calmo': 0.7, 'tranquilo': 0.6, 'joinha': 0.5, 'de leve': 0.4}
    NEGATIVAS: Dict[str, float] = {
        'brabo': 1.0, 'danado': 0.8, 'ver só': 1.2, 'apanhar': 1.5, 'correr': 0.9, 'alcanço': 1.0,
        'raiva': 1.5, 'ódio': 2.0, 'fim': 1.8, 'doer': 1.7, 'avisei': 1.2, 'aguenta': 1.3,
        'prepara': 1.4, 'acordou': 1.1, 'palhaçada': 1.6, 'pediu': 1.3, 'toma': 1.5, 'mexendo': 1.4
    }
    NEUTRAS: Dict[str, float] = {'ouvindo': 0.5, 'olha': 0.4, 'tô de olho': 0.6}

    score_pos = sum(POSITIVAS.get(w, 0.0) for w in POSITIVAS if w in fala_lower)
    score_neg = sum(NEGATIVAS.get(w, 0.0) for w in NEGATIVAS if w in fala_lower)
    score_neu = sum(NEUTRAS.get(w, 0.0) for w in NEUTRAS if w in fala_lower)

    total = score_pos + score_neg + score_neu or 1.0
    valence = (score_pos - score_neg) / total

    arousal = min(1.0, fala.count('!') * 0.20 + (sum(c.isupper() for c in fala) / len(fala or "a")) * 0.50 + score_neg / 5.0)

    dominance = min(1.0, fala.count('!!!') * 0.30 + bool('prepara' in fala_lower or 'aguenta' in fala_lower) * 0.40 + nivel / 60.0)

    classe = "Positivo" if valence > 0.3 else "Negativo" if valence < -0.3 else "Neutro"

    emocoes: List[str] = []
    if score_neg > 2.0 or any(w in fala_lower for w in ('raiva', 'ódio')):
        emocoes.append("Raiva")
    if any(w in fala_lower for w in ('fim', 'doer')):
        emocoes.append("Medo/Ameaça")
    if any(w in fala_lower for w in ('acordou', 'ativado')):
        emocoes.append("Surpresa/Despertar")
    if 'palhaçada' in fala_lower:
        emocoes.append("Desprezo")
    if 'avisei' in fala_lower:
        emocoes.append("Frustração")
    emocoes = emocoes or ["Neutro"]

    nuances = "(Nuances: raiva primitiva → apoteose sobrenatural; vingança mitológica)" if nivel >= 51 else ""

    return {
        "valence": round(valence, 2),
        "arousal": round(arousal, 2),
        "dominance": round(dominance, 2),
        "classificacao": classe,
        "emocoes": ", ".join(emocoes),
        "nuances": nuances
    }


# =============================================================================
#                  DESCRIÇÃO DOS GESTOS E FALAS
# =============================================================================

GESTOS_POR_FAIXA: Dict[Tuple[int, int], List[str]] = {
    (1, 10): [
        {"gesto": "Aponta o dedo indicador bem na cara, balançando devagar de um lado pro outro", "fala": "Ô moleque… vai em paz, mas ó… tô de olho, hein?", "tom": "calmo, quase sorrindo", "expressao": "sobrancelha levantada + leve sorriso de canto", "som": "tsc tsc tsc"},
        {"gesto": "Aponta com dois dedos (indicador + médio), como se fosse revólver de criança", "fala": "Tá me achando bonzinho hoje, é? Então se comporta, viu?", "tom": "levemente debochado", "expressao": "olho semicerrado de desconfiança"},
        {"gesto": "Balança o dedo indicador de um lado pro outro lentamente, como metrônomo", "fala": "Não vem com essa não… eu conheço essa carinha…", "tom": "advertência suave", "expressao": "cabeça levemente inclinada"},
        {"gesto": "Aponta pro lado com o polegar, tipo 'sai daí'", "fala": "Vai brincar lá longe… aqui perto de mim não, que eu te vejo", "tom": "mandão disfarçado de brincadeira", "expressao": "canto da boca torcido"},
        {"gesto": "Aponta pro céu com o indicador, olhando pra cima", "fala": "Deus te vê, eu também. Não esquece disso, rapaz.", "tom": "sério-religioso", "expressao": "olhar para o alto + suspiro"},
        {"gesto": "Aponta pro chão com a mão aberta, mostrando a bagunça", "fala": "Olha a zona que tu fez… arruma isso antes que eu perca a paciência.", "tom": "cansado de arrumar", "expressao": "testa franzida"},
        {"gesto": "Levanta a palma aberta na frente do rosto (sinal de 'pare aí')", "fala": "Calma aí, para tudo! Tá achando que eu sou bobo?", "tom": "firme, mas controlado", "expressao": "olhos arregalados"},
        {"gesto": "Aponta com o mindinho esticado (zoeira máxima)", "fala": "Olha o dedinho te julgando… tu tá muito saidinho hoje, hein?", "tom": "debochado", "expressao": "risadinha contida"},
        {"gesto": "Faz joinha invertido (polegar pra baixo) olhando fixo", "fala": "Tá reprovado nessa palhaçada. Melhora isso aí.", "tom": "desaprovação clara", "expressao": "lábio inferior projetado"},
        {"gesto": "Balança a mão de leve, como quem dispensa", "fala": "Tá bom, vai… mas se eu te pegar de novo, aí lascou.", "tom": "concessão com ameaça leve", "expressao": "sorriso torto"}
    ],
    (11, 20): [
        {"gesto": "Mão aberta bem firme na frente do rosto + 'PARE!'", "fala": "Para com isso AGORA, seu danado! Tá me ouvindo?", "tom": "autoritário", "expressao": "olhos arregalados"},
        {"gesto": "Mão na cintura + cara feia + balança a cabeça", "fala": "Tá me testando, é? Tu sabe que eu não gosto disso…", "tom": "indignado", "expressao": "boca torta de desgosto"},
        {"gesto": "Levanta a mão como se fosse dar um tapa no ar", "fala": "Se tu continuar, vai apanhar de mão cheia, hein!", "tom": "ameaça real", "expressao": "dentes cerrados"},
        {"gesto": "Fecha a mão devagar olhando fixo nos olhos", "fala": "Tô contando até três… um… dois…", "tom": "contagem regressiva perigosa", "expressao": "olhar penetrante"},
        {"gesto": "Aponta com o punho fechado", "fala": "Tu tá pedindo pra apanhar, moleque?", "tom": "raiva contida", "expressao": "veias saltando na testa"},
        {"gesto": "Bate no próprio peito tipo gorila", "fala": "Aqui quem manda sou eu! Entendeu?", "tom": "demonstração de autoridade", "expressao": "peito estufado"},
        {"gesto": "Aponta com o cotovelo empurrando o ar", "fala": "Sai da frente que eu tô nervoso!", "tom": "irritado", "expressao": "narinas dilatadas"},
        {"gesto": "Levanta o braço inteiro pra cima", "fala": "Chega! Chega dessa palhaçada toda!", "tom": "explosão controlada", "expressao": "rosto vermelho"},
        {"gesto": "Balança o braço como ameaça de vir pra cima", "fala": "Quer vir aqui pra ver se eu te pego?", "tom": "desafio", "expressao": "sorriso sádico"},
        {"gesto": "Faz sinal de 'vem aqui' com cara de mau", "fala": "Vem cá… vem cá que eu quero conversar contigo…", "tom": "perigoso (sarcasmo pesado)", "expressao": "sorriso falso"}
    ],
    (21, 35): [
        {"gesto": "Punho fechado bem na frente do próprio rosto", "fala": "Agora tu vai ver só, moleque! Chegou a hora!", "tom": "fúria contida", "expressao": "dentes cerrados"},
        {"gesto": "Punho batendo na palma da outra mão", "fala": "Tá vendo isso? É o som da tua surra chegando…", "tom": "ameaçador", "expressao": "olhos fixos"},
        {"gesto": "Dá um soco forte no ar", "fala": "Era aqui que tu ia levar… mas ainda dá tempo de parar.", "tom": "violento", "expressao": "veias saltando"},
        {"gesto": "Mostra as juntas dos dedos estalando", "fala": "Tô esquentando os dedos… tu sabe o que vem depois.", "tom": "sinistro", "expressao": "sorriso frio"},
        {"gesto": "Torce o punho como se fosse torcer pescoço", "fala": "Tô imaginando teu pescoço aqui dentro… cuidado.", "tom": "ameaçadoramente calmo", "expressao": "olhar vazio"},
        {"gesto": "Faz sombra de mata-leão no ar", "fala": "Vem cá que eu te dou um abraço bem apertadinho…", "tom": "sarcástico perigoso", "expressao": "sorriso torto"},
        {"gesto": "Levanta os dois punhos estilo boxe antigo", "fala": "Bora resolver isso no soco? Tu quer? Eu topo!", "tom": "desafiador", "expressao": "olhos brilhando"},
        {"gesto": "Posição de guarda alta + avança um passo", "fala": "Um passo pra frente e tu já era. Quer testar?", "tom": "ameaçador", "expressao": "olhar fixo"},
        {"gesto": "Dá um passo à frente batendo punho na palma", "fala": "Tô chegando… tô chegando perto de perder a paciência.", "tom": "crescendo", "expressao": "rosto vermelho"},
        {"gesto": "Aponta e fecha o punho com força", "fala": "Agora tu vai ver só, moleque!", "tom": "fúria", "expressao": "muito sério"},
        {"gesto": "Bate as duas palmas bem alto", "fala": "Acabou a moleza! Agora é sério mesmo!", "tom": "explosivo", "expressao": "olhos arregalados", "som": "PLAU"},
        {"gesto": "Corta o ar com a mão de faca", "fala": "Corta essa palhaçada ou eu corto você!", "tom": "agressivo", "expressao": "boca torcida"},
        {"gesto": "Mostra mindinho + polegar (te pego pequeno)", "fala": "Tu é pequeno demais pra mim… te pego no pulo.", "tom": "debochado", "expressao": "risada baixa"},
        {"gesto": "Faz chifre com os dedos olhando feio", "fala": "Tô te amaldiçoando, moleque… cuidado com o que tu faz.", "tom": "místico-raivoso", "expressao": "olhos semicerrados"},
        {"gesto": "Passa o dedo no pescoço (te corte)", "fala": "Te corto, hein? Te corto se continuar!", "tom": "ameaça explícita", "expressao": "sorriso sádico"}
    ],
    (36, 50): [
        {"gesto": "Tira o cinto bem devagar olhando fixo", "fala": "Tira a roupa que o couro vai comer solto hoje.", "tom": "calmo assustador", "expressao": "olhar vazio", "som": "ziiiiip"},
        {"gesto": "Enrola o cinto na mão tipo munhequeira", "fala": "Tô me preparando… tu já pode começar a rezar.", "tom": "concentrado", "expressao": "foco absoluto"},
        {"gesto": "Segura o cinto esticado como chicote", "fala": "Chicote ou cinto? Escolhe rápido que eu uso os dois.", "tom": "sádico", "expressao": "sorriso torto", "som": "tchiiiiiu"},
        {"gesto": "Dobra o cinto no meio e estica", "fala": "Dobra pra doer mais… tu pediu, agora aguenta.", "tom": "vingativo", "expressao": "olhos brilhando"},
        {"gesto": "Estala o cinto no ar (tssssssiu!)", "fala": "Escuta esse barulho… é o som da tua desgraça.", "tom": "ameaçador", "expressao": "narinas dilatadas", "som": "tssssssiu"},
        {"gesto": "Mostra a sola do chinelo com cara de mau", "fala": "Chinelo voador ativado. Corre se puder.", "tom": "sádico brincalhão", "expressao": "sorriso largo"},
        {"gesto": "Tira o chinelo da mão devagar", "fala": "Chinelo na mão… agora tu já sabe o que vem.", "tom": "inevitável", "expressao": "calma mortal"},
        {"gesto": "Segura o chinelo pela ponta balançando", "fala": "Balança… balança… e quando soltar, tu vai sentir.", "tom": "suspense", "expressao": "olhar fixo"},
        {"gesto": "Balança o chinelo como se fosse lançar", "fala": "Três… dois… um… corre!", "tom": "contagem final", "expressao": "sorriso maligno"},
        {"gesto": "Levanta a perna como se fosse dar um chute", "fala": "Chute na cara ou na bunda? Escolhe rápido.", "tom": "violento", "expressao": "dentes à mostra"},
        {"gesto": "Faz menção de correr atrás com braços abertos", "fala": "Pode correr… pode correr que eu te alcanço!", "tom": "caçador", "expressao": "sorriso lento"},
        {"gesto": "Aponta e começa a andar na direção devagar", "fala": "Tô vindo… tô vindo te pegar… devagarinho…", "tom": "aterrorizante", "expressao": "sorriso lento"},
        {"gesto": "Pega o rodo ou cabo de vassoura", "fala": "Rodo na mão… agora é briga de verdade.", "tom": "sério", "expressao": "foco mortal"},
        {"gesto": "Levanta o rodo com as duas mãos", "fala": "Samurai do rodo ativado. Prepara o lombo.", "tom": "épico-raivoso", "expressao": "olhar de guerreiro"},
        {"gesto": "Segura o rodo como samurai e avança devagar", "fala": "Última chance… corre ou enfrenta o velho samurai.", "tom": "final boss", "expressao": "calma letal"}
    ],
    (51, 60): [
        {"gesto": "Cresce garras imaginárias nas mãos", "fala": "TU NÃO SABE COM QUEM TÁ MEXENDO!!!", "tom": "gutural", "expressao": "olhos vermelhos"},
        {"gesto": "Faz pose de garras de lobo + rosnado", "fala": "HOJE É TEU FIM, MOLEQUE!!!", "tom": "rugido", "expressao": "presas à mostra"},
        {"gesto": "Mostra os dentes rangendo (tô com ódio)", "fala": "PREPARA QUE VAI DOER!!!", "tom": "ódio puro", "expressao": "dentes rangendo"},
        {"gesto": "Solta fumaça imaginária pelas narinas", "fala": "EU AVisei… AGORA AGUENTA!!!", "tom": "explosivo", "expressao": "narinas dilatadas", "som": "fsssssh"},
        {"gesto": "Os olhos ficam vermelhos brilhando", "fala": "TÁ VENDO ESSA CARA? É O FIM!!!", "tom": "demoníaco", "expressao": "olhos brilhando"},
        {"gesto": "O cabelo começa a levantar sozinho", "fala": "NÃO TEM MAIS VOLTA… PREPARA!!!", "tom": "sobrenatural", "expressao": "aura começando"},
        {"gesto": "O chão treme + barulho de trovão", "fala": "O VELHO ACORDOU!!! ACORDOU DE VEZ!!!", "tom": "ecoando", "expressao": "rosto iluminado por raio", "som": "trovão"},
        {"gesto": "O céu escurece + ventania", "fala": "CHEGA DE PALHAÇADA!!! CHEGA!!!", "tom": "apocalíptico", "expressao": "cabelo voando"},
        {"gesto": "Trovão ao fundo + raio caindo", "fala": "TU PEDIU… AGORA TOMA!!!", "tom": "divino", "expressao": "olhos faiscando", "som": "KRAKATUM"},
        {"gesto": "Vira Super Saiyajin avô (cabelo dourado, aura)", "fala": "SUPER SAIYAJIN AVÔ ATIVADO!!! HOJE É TEU FIM, MOLEQUE!!!", "tom": "rugido cósmico", "expressao": "aura dourada"}
    ]
}

FALAS_BASE: Dict[range, str] = {
    range(1, 11): "Vai em paz, moleque... mas ó, tô de olho!",
    range(11, 21): "Tá me ouvindo, seu danado?",
    range(21, 36): "Agora tu vai ver só, moleque!",
    range(36, 51): "Pode correr que eu te alcanço, rapaz!"
}

FALAS_SUPER: List[str] = [
    "TU NÃO SABE COM QUEM TÁ MEXENDO!!!", "HOJE É TEU FIM, MOLEQUE!!!",
    "PREPARA QUE VAI DOER!!!", "EU AVisei, AGORA AGUENTA!!!",
    "TÁ VENDO ESSA CARA? É O FIM!!!", "NÃO TEM MAIS VOLTA, PREPARA!!!",
    "O VELHO ACORDOU!!!", "CHEGA DE PALHAÇADA!!!",
    "TU PEDIU, AGORA TOMA!!!", "SUPER SAIYAJIN AVÔ ATIVADO!!!"
]


def gesto_do_velho(n: int) -> str:
    """
    Gera a descrição do gesto e fala para um nível de bronca, incluindo análise de sentimento.
    Levanta ValueError se n inválido ou fala/gesto não encontrado.
    """
    if not 1 <= n <= 60:
        raise ValueError(f"Nível {n} fora da escala (1–60)")

    # Gestos
    gesto = None
    per_gesto_meta = None
    for (ini, fim), lista in GESTOS_POR_FAIXA.items():
        if ini <= n <= fim:
            idx = n - ini
            if idx < len(lista):
                gesto = lista[idx]
            break
    if gesto is None:
        raise ValueError(f"Gestos não encontrados para nível {n}")

    # normalize gesto entry: support both simple str and dict with metadata
    if isinstance(gesto, dict):
        gesto_text = gesto.get('gesto') or ''
        per_gesto_meta = gesto
    else:
        gesto_text = gesto

    # Falas: prefer per-gesture override when provided, else fall back to range/global defaults
    fala = None
    if per_gesto_meta is not None and 'fala' in per_gesto_meta:
        fala = per_gesto_meta['fala']
    else:
        fala = next((texto for faixa, texto in FALAS_BASE.items() if n in faixa), None)
        if fala is None and n >= 51:
            idx = n - 51
            if idx < len(FALAS_SUPER):
                fala = FALAS_SUPER[idx]
    if fala is None:
        raise ValueError(f"Fala não encontrada para nível {n}")

    sent = analisar_sentimento_complexo(fala, n)
    sent_str = (
        f" (Sent: {sent['classificacao']} | V:{sent['valence']} A:{sent['arousal']} "
        f"D:{sent['dominance']} | {sent['emocoes']}{sent['nuances']})"
    )

    # Append available per-gesture meta (Tom / Expressão / Som) to the output
    meta_parts = []
    if per_gesto_meta is not None:
        if 'tom' in per_gesto_meta:
            meta_parts.append(f"Tom: {per_gesto_meta['tom']}")
        if 'expressao' in per_gesto_meta:
            meta_parts.append(f"Expressão: {per_gesto_meta['expressao']}")
        if 'som' in per_gesto_meta:
            meta_parts.append(f"Som: {per_gesto_meta['som']}")
    meta_str = f" [{' | '.join(meta_parts)}]" if meta_parts else ''

    return f"{n:02d}) {gesto_text} → \"{fala}\"{sent_str}{meta_str}"

# resumo_gesto moved to module scope so main and other functions can call it
def resumo_gesto(lvl: int, max_len: int = 80) -> str:
    """Retorna uma versão curta do gesto para exibição (evita textos muito longos)."""
    try:
        full = gesto_do_velho(lvl)
    except Exception:
        return str(lvl)
    try:
        s = full.split(') ', 1)[1].split(' →')[0]
        if len(s) > max_len:
            s = s[:max_len - 3] + '...'
        return s
    except Exception:
        return (full[:max_len - 3] + '...') if len(full) > max_len else full


# =============================================================================
#                  TRANSFORMER AVANÇADO (com MoE e GQA)
# =============================================================================

if torch is not None:
    class MoELayer(nn.Module):
        """Simples Mixture-of-Experts layer."""
        def __init__(self, d_model: int, num_experts: int = 4, expert_dim: int = 256):
            super().__init__()
            self.gate = nn.Linear(d_model, num_experts)
            self.experts = nn.ModuleList([nn.Sequential(
                nn.Linear(d_model, expert_dim),
                nn.GELU(),
                nn.Linear(expert_dim, d_model)
            ) for _ in range(num_experts)])

        def forward(self, x: 'Tensor') -> 'Tensor':  # type: ignore
            gate_scores = torch.softmax(self.gate(x), dim=-1)
            expert_outputs = torch.stack([expert(x) for expert in self.experts], dim=-1)
            return (gate_scores.unsqueeze(-2) * expert_outputs).sum(dim=-1)

    class GroupedQueryAttention(nn.Module):
        """Grouped-Query Attention for efficiency."""
        def __init__(self, d_model: int, nhead: int, num_groups: int = 4):
            super().__init__()
            self.nhead = nhead
            # Ensure num_groups is between 1 and nhead and divides nhead to avoid zero repeats
            gp = min(max(1, num_groups), nhead)
            # reduce gp until it divides nhead (guarantees integer repeat_interleave > 0)
            while gp > 1 and (self.nhead % gp != 0):
                gp -= 1
            self.num_groups = gp
            self.head_dim = d_model // nhead
            self.q_proj = nn.Linear(d_model, d_model)
            self.k_proj = nn.Linear(d_model, self.head_dim * self.num_groups)
            self.v_proj = nn.Linear(d_model, self.head_dim * self.num_groups)
            self.o_proj = nn.Linear(d_model, d_model)

        def forward(self, x: 'Tensor', mask: Optional['Tensor'] = None) -> 'Tensor':
            B, T, C = x.shape
            q = self.q_proj(x).view(B, T, self.nhead, self.head_dim).permute(0, 2, 1, 3)
            k = self.k_proj(x).view(B, T, self.num_groups, self.head_dim).permute(0, 2, 1, 3)
            v = self.v_proj(x).view(B, T, self.num_groups, self.head_dim).permute(0, 2, 1, 3)
            k = k.repeat_interleave(self.nhead // self.num_groups, dim=1)
            v = v.repeat_interleave(self.nhead // self.num_groups, dim=1)
            attn = (q @ k.transpose(-2, -1)) / (self.head_dim ** 0.5)
            if mask is not None:
                attn = attn.masked_fill(mask == 0, float('-inf'))
            attn = torch.softmax(attn, dim=-1)
            out = attn @ v
            return self.o_proj(out.permute(0, 2, 1, 3).reshape(B, T, C))

    # Optional Flash + RoPE attention from the memory-optimized implementation
    class FlashGroupedQueryAttention(nn.Module):
        def __init__(self, d_model: int, nhead: int, num_groups: int = 4, max_seq_len: int = 8192, dropout: float = 0.0):
            super().__init__()
            self.nhead = nhead
            self.num_groups = num_groups
            self.head_dim = d_model // nhead
            self.dropout_p = dropout

            self.q_proj = nn.Linear(d_model, d_model)
            self.k_proj = nn.Linear(d_model, self.head_dim * num_groups)
            self.v_proj = nn.Linear(d_model, self.head_dim * num_groups)
            self.o_proj = nn.Linear(d_model, d_model)

            self.register_buffer("freqs_cis", precompute_rope_freqs(self.head_dim, max_seq_len))

        def forward(self, x: 'Tensor', causal: bool = True) -> 'Tensor':
            B, T, C = x.shape

            q = self.q_proj(x).view(B, T, self.nhead, self.head_dim).transpose(1, 2)
            k = self.k_proj(x).view(B, T, self.num_groups, self.head_dim).transpose(1, 2)
            v = self.v_proj(x).view(B, T, self.num_groups, self.head_dim).transpose(1, 2)

            k = k.repeat_interleave(self.nhead // self.num_groups, dim=1)
            v = v.repeat_interleave(self.nhead // self.num_groups, dim=1)

            q = apply_rope(q, self.freqs_cis[:T])
            k = apply_rope(k, self.freqs_cis[:T])

            if FLASH_ATTENTION_AVAILABLE and torch.cuda.is_available():
                q, k, v = [x.transpose(1, 2) for x in (q, k, v)]  # (B, T, H, D)
                out = flash_attn_func(
                    q, k, v,
                    dropout_p=self.dropout_p if self.training else 0.0,
                    causal=causal,
                    softmax_scale=1.0 / math.sqrt(self.head_dim)
                )
                out = out.transpose(1, 2)
            else:
                out = torch.nn.functional.scaled_dot_product_attention(
                    q, k, v,
                    dropout_p=self.dropout_p if self.training else 0.0,
                    is_causal=causal
                )

            out = out.transpose(1, 2).contiguous().view(B, T, C)
            return self.o_proj(out)

    class AdvancedTransformerPredictor(nn.Module):
        """
        Transformer avançado com MoE, GQA, RoPE e suporte a Flash Attention (opcional).
        Adiciona hooks para activation checkpointing quando solicitado.
        """
        def __init__(
            self,
            seq_len: int = 5,
            d_model: int = 128,  # Aumentado para complexidade
            nhead: int = 8,
            num_layers: int = 4,  # Mais camadas
            dropout: float = 0.1,
            num_classes: int = 60,
            num_experts: int = 4,
            num_groups: int = 4,
            use_flash: bool = False,
            max_seq_len: int = 8192
        ):
            super().__init__()
            self.embedding = nn.Embedding(num_classes + 1, d_model)
            self.pos_encoder = nn.Parameter(torch.zeros(1, seq_len, d_model))
            self.norm = nn.RMSNorm(d_model)
            self.use_flash = use_flash and FLASH_ATTENTION_AVAILABLE
            self.seq_len = seq_len

            layers = []
            for _ in range(num_layers):
                attn_cls = FlashGroupedQueryAttention if self.use_flash else GroupedQueryAttention
                if self.use_flash:
                    layers.append(attn_cls(d_model, nhead, num_groups, max_seq_len))
                else:
                    layers.append(attn_cls(d_model, nhead, num_groups))
                layers.append(MoELayer(d_model, num_experts))
                layers.append(nn.Dropout(dropout))
                layers.append(nn.RMSNorm(d_model))
            self.layers = nn.ModuleList(layers)
            self.final_norm = nn.RMSNorm(d_model)
            self.fc = nn.Linear(d_model, num_classes)
            self.checkpoint_activations = False

        def _checkpointed_attn_block(self, layer: nn.Module, x: 'Tensor') -> 'Tensor':
            attn_out = layer(x)
            # attn_out might be tensor or tuple; normalize
            if isinstance(attn_out, tuple):
                attn_out = attn_out[0]
            x = x + attn_out
            return x

        def _checkpointed_moe_block(self, layer: nn.Module, x: 'Tensor') -> 'Tensor':
            moe_out = layer(x)
            x = x + moe_out
            return x

        def forward(self, x: 'Tensor') -> 'Tensor':
            x = self.embedding(x) + self.pos_encoder
            x = self.norm(x)
            # layers are groups of 4: attn, moe, drop, norm
            for i in range(0, len(self.layers), 4):
                attn = self.layers[i]
                moe = self.layers[i+1]
                drop = self.layers[i+2]
                norm = self.layers[i+3]

                if getattr(self, 'checkpoint_activations', False) and torch_checkpoint is not None:
                    x = torch_checkpoint(self._checkpointed_attn_block, attn, x, preserve_rng_state=False)
                    x = torch_checkpoint(self._checkpointed_moe_block, moe, x, preserve_rng_state=False)
                else:
                    x = self._checkpointed_attn_block(attn, x)
                    x = self._checkpointed_moe_block(moe, x)

                x = drop(x)
                x = norm(x)

            x = self.final_norm(x)
            return self.fc(x[:, -1, :])

    def generate_fake_sequences(n: int = 1200, seq_len: int = 6, max_level: int = 60) -> List[List[int]]:
        """Gera sequências sintéticas ordenadas."""
        return [sorted(random.sample(range(1, max_level + 1), seq_len)) for _ in range(n)]

    # RoPE helpers (borrowed from optimized implementation)
    def precompute_rope_freqs(dim: int, max_seq_len: int = 8192, theta: float = 10000.0) -> 'Tensor':
        freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))
        t = torch.arange(max_seq_len, device=freqs.device)
        freqs = torch.outer(t, freqs).float()
        freqs_cis = torch.polar(torch.ones_like(freqs), freqs)
        return freqs_cis

    def apply_rope(x: 'Tensor', freqs_cis: 'Tensor') -> 'Tensor':
        x_ = x.float().reshape(*x.shape[:-1], -1, 2)
        freqs_cis = freqs_cis.view(1, x_.shape[1], 1, x_.shape[-2], 1)
        x_out = torch.view_as_complex(x_ * freqs_cis)
        return torch.view_as_real(x_out).flatten(3).type_as(x)

    def carregar_sequencias_csv(path: str) -> List[List[int]]:
        """Carrega sequências válidas de um CSV, com fallback sem pandas."""
        path = Path(path)
        if not path.is_file():
            logger.warning(f"Arquivo {path} não encontrado.")
            return []

        sequencias: List[List[int]] = []
        try:
            if pd is not None:
                df = pd.read_csv(path, header=None, dtype=str)
                for _, row in df.iterrows():
                    txt = ','.join(str(x) for x in row if pd.notna(x)).replace(';', ',')
                    nums = [int(p.strip()) for p in txt.split(',') if p.strip().isdigit()]
                    if len(nums) == 6 and all(1 <= x <= 60 for x in nums):
                        sequencias.append(nums)
            else:
                with open(path, 'r', encoding='utf-8') as f:
                    for line in f:
                        line = line.split('/*')[0].strip()
                        if not line:
                            continue
                        nums = [int(p.strip()) for p in line.replace(';', ',').split(',') if p.strip().isdigit()]
                        if len(nums) == 6 and all(1 <= x <= 60 for x in nums):
                            sequencias.append(nums)
            logger.info(f"{len(sequencias)} sequências válidas carregadas de {path}.")
        except Exception as e:
            logger.error(f"Erro ao carregar {path}: {e}")
        return sequencias

    def topk_accuracy(logits: 'Tensor', targets: 'Tensor', ks: Tuple[int, ...] = (1, 3, 6)) -> List[float]:
        """Calcula acurácia top-k para logits vs targets."""
        probs = torch.softmax(logits, dim=-1)
        topk_vals, topk_idx = probs.topk(max(ks), dim=-1)
        return [(topk_idx[:, :k] == targets.unsqueeze(1)).any(1).float().mean().item() for k in ks]

    def prever_proxima_sequencia(model: nn.Module, seq: List[int], device: torch.device, top_k: int = 6, return_probs: bool = False) -> List[Any]:
        """Prevê os top-k próximos níveis usando o modelo.
        Quando `return_probs=True` devolve lista de tuples (nivel, prob) com prob no intervalo [0,1].
        Compatível com chamadas existentes (return_probs False devolve lista de ints).
        """
        model.eval()
        with torch.no_grad():
            seq_padded = seq[-model.pos_encoder.size(1):] + [0] * max(0, model.pos_encoder.size(1) - len(seq))
            try:
                model_dev = next(model.parameters()).device
            except StopIteration:
                model_dev = device
            x = torch.tensor([seq_padded], dtype=torch.long, device=model_dev)
            try:
                device_type = 'cuda' if getattr(model_dev, 'type', '') == 'cuda' else 'cpu'
                with torch.amp.autocast(device_type=device_type):
                    logits = model(x)
            except Exception:
                logits = model(x)
            probs = torch.softmax(logits.float(), dim=-1).squeeze(0).cpu().numpy()
            top_idx = probs.argsort()[-top_k:][::-1]
            topk = [(int(i+1), float(probs[i])) for i in top_idx]
            if return_probs:
                return topk
            return [lvl for lvl, _ in topk]


# =============================================================================
#                  Ensure helper functions exist even when torch is missing
# =============================================================================

if 'carregar_sequencias_csv' not in globals():
    def carregar_sequencias_csv(path: str) -> List[List[int]]:
        path = Path(path)
        if not path.is_file():
            logger.warning(f"Arquivo {path} não encontrado.")
            return []
        sequencias: List[List[int]] = []
        try:
            with open(path, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.split('/*')[0].strip()
                    if not line:
                        continue
                    nums = [int(p.strip()) for p in line.replace(';', ',').split(',') if p.strip().isdigit()]
                    if len(nums) == 6 and all(1 <= x <= 60 for x in nums):
                        sequencias.append(nums)
            logger.info(f"{len(sequencias)} sequências válidas carregadas de {path}.")
        except Exception as e:
            logger.error(f"Erro ao carregar {path}: {e}")
        return sequencias

if 'generate_fake_sequences' not in globals():
    def generate_fake_sequences(n: int = 1200, seq_len: int = 6, max_level: int = 60) -> List[List[int]]:
        return [sorted(random.sample(range(1, max_level + 1), seq_len)) for _ in range(n)]

# =============================================================================
#                  FUNÇÃO PRINCIPAL
# =============================================================================

def main() -> None:
    global SEED
    parser = argparse.ArgumentParser(description="Treino e previsão de escalada de bronca com Transformer avançado")
    parser.add_argument('--csv', default='sequencias_bronca.csv', help='Arquivo com sequências reais')
    parser.add_argument('--epochs', type=int, default=200, help='Número de épocas de treino')
    parser.add_argument('--batch-size', type=int, default=256, help='Tamanho do batch')
    parser.add_argument('--lr', type=float, default=0.001, help='Taxa de aprendizado')
    parser.add_argument('--save', default='best_bronca_adv.pt', help='Caminho para salvar o modelo')
    parser.add_argument('--save-prefix', default='', help='Prefixo para arquivos salvos (checkpoint/report/export)')
    parser.add_argument('--seed', type=int, default=None, help='Random seed (overrides default)')
    parser.add_argument('--fake-data', type=int, default=1200, help='Número de sequências sintéticas a gerar')
    parser.add_argument('--device', default=None, help='Device override: cpu | cuda | cuda:0 etc.')
    parser.add_argument('--amp', action='store_true', help='Use mixed precision (AMP) quando disponível')
    parser.add_argument('--num-workers', type=int, default=2, help='Número de workers para DataLoader')
    parser.add_argument('--pin-memory', action='store_true', help='Ativar pin_memory nos DataLoaders (bom para GPU)')
    parser.add_argument('--move-batches-to-device', action='store_true', help='Mover batches para device dentro do collate (somente seguro com num-workers=0)')
    parser.add_argument('--data-parallel', action='store_true', help='Usar nn.DataParallel quando houver múltiplas GPUs')
    parser.add_argument('--grad-clip', type=float, default=0.0, help='Max norm para clipping de gradiente (0 = desativado)')
    parser.add_argument('--use-flash', action='store_true', help='Usar Flash Attention quando disponível (memória/velocidade)')
    parser.add_argument('--checkpoint-activations', action='store_true', help='Ativar activation checkpointing para reduzir uso de memória')

    # Hyperparameters exposable to the sweep controller
    parser.add_argument('--d-model', type=int, default=128, help='Dimensão de embedding / d_model')
    parser.add_argument('--nhead', type=int, default=8, help='Número de cabeças de atenção')
    parser.add_argument('--num-layers', type=int, default=4, help='Número de camadas do Transformer')
    parser.add_argument('--dropout', type=float, default=0.1, help='Dropout aplicado nas camadas')
    parser.add_argument('--weight-decay', type=float, default=1e-5, help='Weight decay para o otimizador')
    parser.add_argument('--optimizer', choices=['adam','adamw','sgd'], default='adamw', help='Otimizador a ser usado')
    parser.add_argument('--scheduler', choices=['cosine','none'], default='none', help='Scheduler de LR')

    parser.add_argument('--compile', action='store_true', help='Tentar usar torch.compile para acelerar/otimizar o modelo se disponível')
    parser.add_argument('--resume', default=None, help='Caminho para checkpoint para retomar o treino (opcional)')
    parser.add_argument('--accumulate-steps', type=int, default=1, help='Gradient accumulation steps (1 = normal)')
    parser.add_argument('--no-train', action='store_true', help='Pular treino, usar heurística')
    parser.add_argument('--no-print', action='store_true', help='Suprimir impressões de previsões (útil para sweeps)')
    parser.add_argument('--quiet', action='store_true', help='Menos saídas verbosas')
    parser.add_argument('--log-level', default='INFO', choices=[lvl.value for lvl in LogLevel], help='Nível de log')
    parser.add_argument('--log-file', default=None, help='Arquivo para logs')

    # Monitoring / early-stopping (exposed so CI/tests can set deterministic behavior)
    parser.add_argument('--monitor', default='val_loss', choices=['val_loss','val_top1','val_top3','real_top3'], help='Métrica a ser monitorada para early-stop / salvar melhor')
    parser.add_argument('--early-stopping-patience', type=int, default=0, help='Patience para early stopping (0 = desativado)')
    parser.add_argument('--save-best-by', choices=['val_loss','val_top1'], default='val_loss', help='Critério para salvar o melhor checkpoint')

    args = parser.parse_args()
    if args.log_file:
        file_handler = logging.FileHandler(args.log_file)
        file_handler.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
        logger.addHandler(file_handler)
    logging.getLevelName(args.log_level)

    # Apply seed from args and re-seed RNGs (only if user provided one)
    if args.seed is not None:
        SEED = args.seed
    random.seed(SEED)
    if np is not None:
        np.random.seed(SEED)
    if torch is not None:
        torch.manual_seed(SEED)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(SEED)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

    # Device selection (CLI override wins). Respect environment override (CUDA_VISIBLE_DEVICES="").
    if os.environ.get('CUDA_VISIBLE_DEVICES', None) == "":
        if args.device and str(args.device).startswith('cuda'):
            logger.warning('CUDA_VISIBLE_DEVICES is empty — overriding requested CUDA device to cpu')
        args.device = 'cpu'

    if torch is None:
        device = 'cpu'
    else:
        device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    # Pin-memory is only useful for CUDA; silently disable when running on CPU
    if getattr(device, 'type', 'cpu') != 'cuda' and args.pin_memory:
        logger.info('Disabling pin_memory because device is not CUDA')
        args.pin_memory = False

    # Carregar dados reais
    sequencias_reais = carregar_sequencias_csv(args.csv)
    if not sequencias_reais:
        logger.info("Gerando sequências sintéticas como fallback.")
        sequencias_reais = generate_fake_sequences(40) if torch is not None else [sorted(random.sample(range(1, 61), 6)) for _ in range(40)]

    if torch is None or args.no_train:
        logger.info("Modo heurístico ativado.")
        from collections import Counter
        cnt = Counter(sum(sequencias_reais, []))
        populares = [x for x, _ in cnt.most_common(60)]

        # Heuristic predictions and a minimal evaluation report to support sweep runs
        SEQ_LEN = 5
        examples = []
        hits = {1: 0, 3: 0, 6: 0}
        total = 0

        for i, seq in enumerate(sequencias_reais, 1):
            # preserve order: recent elements then popular ones, unique and truncated
            cand = list(dict.fromkeys(seq[-5:] + populares))[:6]
            cand = sorted(cand)
            target = seq[SEQ_LEN] if len(seq) > SEQ_LEN else None
            if target is not None:
                total += 1
                if target in cand[:1]:
                    hits[1] += 1
                if target in cand[:3]:
                    hits[3] += 1
                if target in cand[:6]:
                    hits[6] += 1

            # build simple preds list (descending pseudo-probabilities)
            preds = [{'lvl': int(l), 'prob': float(round(1.0/(idx+1), 3))} for idx, l in enumerate(cand)]
            examples.append({'input': seq[:SEQ_LEN], 'target': target, 'preds': preds})

            if not args.no_print:
                print(f"Seq {i}: {seq}")
                print("Previsão heurística:", cand)
                print("-" * 60)
                for lvl in cand:
                    print(gesto_do_velho(lvl))
                    print("─" * 50)
                print("=" * 70 + "\n")

        real_topk = {'top1': None, 'top3': None, 'top6': None}
        if total > 0:
            real_topk = {'top1': hits[1] / total, 'top3': hits[3] / total, 'top6': hits[6] / total}

        report = {
            'mode': 'heuristic',
            'real_topk': real_topk,
            'val_topk': None,
            'examples': examples,
            'meta': {
                'save_prefix': args.save_prefix,
                'seed': SEED,
                'epochs': args.epochs,
                'batch_size': args.batch_size,
                'device': str(device),
                'timestamp': datetime.now().isoformat()
            }
        }

        try:
            rpt_path = f"{args.save_prefix}evaluation_report.json"
            with open(rpt_path, 'w', encoding='utf-8') as f:
                json.dump(report, f, indent=2, ensure_ascii=False)
            logger.info(f"Relatório heurístico salvo em {rpt_path}")
        except Exception as e:
            logger.warning(f"Falha ao salvar relatório heurístico: {e}")

        return

    # Preparar dataset
    SEQ_LEN = 5
    TOP_K = 6
    todas_sequencias = sequencias_reais + generate_fake_sequences(args.fake_data)  # type: ignore
    X: List[List[int]] = []
    y: List[int] = []
    for seq in todas_sequencias:
        for i in range(len(seq) - SEQ_LEN):
            X.append(seq[i : i + SEQ_LEN])
            y.append(seq[i + SEQ_LEN] - 1)

    if not X:
        logger.error("Nenhum dado para treino.")
        return

    X_np = np.array(X, dtype=np.int64)
    y_np = np.array(y, dtype=np.int64)

    # Deterministic stratified split (falls back to random permutation if stratification not possible).
    rng = np.random.RandomState(SEED)
    try:
        # group indices by class (y_np contains 0-based targets)
        by_class = {}
        for i, cls in enumerate(y_np):
            by_class.setdefault(int(cls), []).append(i)
        train_idx_list = []
        val_idx_list = []
        for cls, idxs in by_class.items():
            rng.shuffle(idxs)
            n_val = max(int(0.2 * len(idxs)), 0)
            # ensure at least `min_val_per_class` when possible
            if n_val < args.min_val_per_class and len(idxs) > args.min_val_per_class:
                n_val = args.min_val_per_class
            cut = len(idxs) - n_val
            if cut <= 0:
                # too few examples for this class: give one to val if possible
                cut = max(0, len(idxs) - 1)
            train_idx_list.extend(idxs[:cut])
            val_idx_list.extend(idxs[cut:])
        if len(val_idx_list) == 0 or len(train_idx_list) == 0:
            raise ValueError('Stratified split produced empty train/val — falling back to global split')
        train_idx = np.array(rng.permutation(train_idx_list), dtype=np.int64)
        val_idx = np.array(rng.permutation(val_idx_list), dtype=np.int64)
    except Exception:
        # fallback: global deterministic permutation
        perm = rng.permutation(len(X_np))
        split = int(0.8 * len(X_np))
        train_idx, val_idx = perm[:split], perm[split:]

    train_ds = TensorDataset(torch.from_numpy(X_np[train_idx]), torch.from_numpy(y_np[train_idx]))
    val_ds = TensorDataset(torch.from_numpy(X_np[val_idx]), torch.from_numpy(y_np[val_idx]))

    def _worker_init_fn(worker_id):
        s = SEED + worker_id
        random.seed(s)
        if np is not None:
            np.random.seed(s)
        try:
            torch.manual_seed(s)
        except Exception:
            pass

    move_batches = bool(args.move_batches_to_device or device.type == 'cuda')
    if move_batches and args.num_workers > 0 and device.type == 'cuda':
        logger.warning('Not moving batches inside collate because num_workers>0; falling back to main-loop transfer')
        move_batches = False

    def _collate_fn(batch):
        xb = torch.stack([b[0] for b in batch])
        yb = torch.stack([b[1] for b in batch])
        if move_batches:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
        return xb, yb

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=args.pin_memory, worker_init_fn=_worker_init_fn, collate_fn=_collate_fn, persistent_workers=(args.num_workers>0))
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=args.pin_memory, worker_init_fn=_worker_init_fn, collate_fn=_collate_fn, persistent_workers=(args.num_workers>0))

    # Modelo avançado e otimização
    # device already determined above (respecting --device and CUDA_VISIBLE_DEVICES)
    model = AdvancedTransformerPredictor(
        seq_len=SEQ_LEN,
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
        dropout=args.dropout,
        use_flash=args.use_flash
    ).to(device) 

    # optional compile for speed/memory improvements
    if getattr(args, 'compile', False) and hasattr(torch, 'compile'):
        # For older GPUs (compute capability < 7.0) prefer non-Triton backends (aot_eager/eager)
        orig_model = model
        try:
            cc = None
            if torch.cuda.is_available():
                dev_prop = torch.cuda.get_device_properties(0)
                cc = dev_prop.major
        except Exception:
            cc = None

        if cc is not None and cc < 7:
            compile_backends = ['aot_eager', 'eager', None]
        else:
            compile_backends = [None, 'aot_eager', 'eager']

        compiled_success = False
        chosen_compile_backend = None
        for b in compile_backends:
            try:
                if b is None:
                    model = torch.compile(orig_model)
                    logger.info('Model compiled with torch.compile (default backend)')
                else:
                    model = torch.compile(orig_model, backend=b)
                    logger.info(f'Model compiled with torch.compile (backend={b})')
                compiled_success = True
                chosen_compile_backend = b
                break
            except Exception as e:
                backend_name = b or 'default'
                logger.warning(f'torch.compile backend {backend_name} failed: {e}')
        if not compiled_success:
            model = orig_model
            logger.info('Continuing without torch.compile')

    # set runtime config on model
    model.checkpoint_activations = bool(getattr(args, 'checkpoint_activations', False))

    # Otimizador configurável pelo sweep
    if args.optimizer == 'adamw':
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    elif args.optimizer == 'adam':
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    elif args.optimizer == 'sgd':
        optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, momentum=0.9)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    # Scheduler opcional
    scheduler = None
    if args.scheduler == 'cosine':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs) 

    # AMP / mixed precision support (only effective on CUDA when --amp)
    use_amp = bool(args.amp and getattr(device, 'type', 'cpu') == 'cuda')
    if use_amp:
        try:
            scaler = torch.amp.GradScaler()
        except Exception:
            try:
                scaler = torch.cuda.amp.GradScaler()
            except Exception:
                scaler = None
    else:
        scaler = None

    def _autocast_cm():
        try:
            return torch.amp.autocast()
        except TypeError:
            try:
                return torch.amp.autocast(device_type='cuda')
            except TypeError:
                return torch.cuda.amp.autocast()

    best_loss = float("inf")
    best_epoch = None
    start_epoch = 1

    # Support for resuming training from a checkpoint (loads model +/- optimizer/scheduler state)
    if args.resume:
        try:
            ckpt = torch.load(args.resume, map_location=device)
            # Determine model state payload like the robust loader used after training
            if isinstance(ckpt, dict):
                if 'model_state' in ckpt:
                    state = ckpt['model_state']
                elif 'state_dict' in ckpt:
                    state = ckpt['state_dict']
                elif 'model' in ckpt and isinstance(ckpt['model'], dict):
                    state = ckpt['model']
                else:
                    keys = set(ckpt.keys())
                    if keys & set(model.state_dict().keys()):
                        state = {k: v for k, v in ckpt.items() if k in model.state_dict().keys()}
                    else:
                        state = None
                        for v in ckpt.values():
                            if isinstance(v, dict) and (set(v.keys()) & set(model.state_dict().keys())):
                                state = v
                                break
                        if state is None:
                            state = ckpt
            else:
                state = ckpt

            model.load_state_dict(state)
            logger.info(f"Model weights loaded from {args.resume}")

            if isinstance(ckpt, dict) and 'epoch' in ckpt:
                start_epoch = ckpt.get('epoch', 0) + 1
                best_loss = ckpt.get('best_loss', best_loss)
                best_epoch = ckpt.get('best_epoch', best_epoch)
                logger.info(f"Resuming from epoch {start_epoch} (best_epoch={best_epoch}, best_val_loss={best_loss})")

            # restore optimizer/scheduler states if present (best-effort)
            if isinstance(ckpt, dict) and 'optimizer_state' in ckpt:
                try:
                    optimizer.load_state_dict(ckpt['optimizer_state'])
                    logger.info("Optimizer state restored from checkpoint")
                except Exception as e:
                    logger.warning(f"Failed to restore optimizer state: {e}")
            if isinstance(ckpt, dict) and 'scheduler_state' in ckpt and 'scheduler' in locals() and scheduler is not None:
                try:
                    scheduler.load_state_dict(ckpt['scheduler_state'])
                    logger.info("Scheduler state restored from checkpoint")
                except Exception as e:
                    logger.warning(f"Failed to restore scheduler state: {e}")
        except Exception as e:
            logger.warning(f"Failed to resume from {args.resume}: {e}")

    # graceful interrupt handler: save a checkpoint if interrupted
    def _save_on_interrupt(signum, frame):
        ts = datetime.now().strftime('%Y%m%d_%H%M%S')
        path = f"{args.save_prefix}{args.save}" if args.save_prefix else f"interrupted_{ts}.pt"
        try:
            state = model.state_dict()
            torch.save({'model_state': state, 'epoch': epoch if 'epoch' in locals() else None, 'best_loss': best_loss, 'best_epoch': best_epoch, 'seed': SEED}, path)
            logger.info(f"Saved interrupted checkpoint to {path} (signal {signum})")
        except Exception as e:
            logger.error(f"Failed to save interrupted checkpoint: {e}")
        raise SystemExit

    try:
        signal.signal(signal.SIGINT, _save_on_interrupt)
        signal.signal(signal.SIGTERM, _save_on_interrupt)
    except Exception:
        pass

    acc_steps = max(1, int(getattr(args, 'accumulate_steps', 1)))

    # Early-stopping / monitoring setup
    patience = int(getattr(args, 'early_stopping_patience', args.early_stopping_patience if hasattr(args, 'early_stopping_patience') else args.early_stopping_patience)) if hasattr(args, 'early_stopping_patience') else args.early_stopping_patience
    monitor = getattr(args, 'monitor', 'val_top1')
    # best_monitored holds the best value according to monitor (higher is better for top1)
    best_monitored = None
    no_improve = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        step = 0
        optimizer.zero_grad()
        for xb, yb in train_loader:
            if not move_batches:
                xb = xb.to(device, non_blocking=bool(args.pin_memory))
                yb = yb.to(device, non_blocking=bool(args.pin_memory))

            with _autocast_cm() if use_amp else (nullcontext() if 'nullcontext' in globals() else torch.no_grad):
                out = model(xb)
                loss = criterion(out, yb) / acc_steps

            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            step += 1
            if step % acc_steps == 0:
                if scaler is not None:
                    if args.grad_clip and args.grad_clip > 0.0:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    if args.grad_clip and args.grad_clip > 0.0:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                    optimizer.step()
                optimizer.zero_grad()

            train_loss += loss.item() * xb.size(0) * acc_steps
        train_loss /= len(train_ds) if len(train_ds) > 0 else float('nan')

        model.eval()
        val_loss = 0.0
        logits_all, targets_all = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                out = model(xb)
                val_loss += criterion(out, yb).item() * xb.size(0)
                logits_all.append(out.cpu())
                targets_all.append(yb.cpu())

        val_loss /= len(val_ds)
        top1, top3, top6 = topk_accuracy(torch.cat(logits_all), torch.cat(targets_all))

        # Determine monitored value (support val_top1/val_top3/val_top6 and val_loss)
        monitored_value = None
        if isinstance(monitor, str) and monitor.startswith('val_top'):
            # map monitor name to the computed top-k values
            mapping = {'val_top1': top1, 'val_top3': top3, 'val_top6': top6}
            if monitor in mapping:
                monitored_value = float(mapping[monitor])
                higher_is_better = True
            else:
                logger.warning(f"Requested monitor '{monitor}' not available; falling back to val_loss")
                monitored_value = float(val_loss)
                higher_is_better = False
        elif monitor == 'val_loss':
            monitored_value = float(val_loss)
            higher_is_better = False
        else:
            logger.warning(f"Unknown monitor '{monitor}' — defaulting to val_loss")
            monitored_value = float(val_loss)
            higher_is_better = False

        # Save best checkpoint according to --save-best-by
        save_criterion = getattr(args, 'save_best_by', 'val_loss')
        should_save = False
        if save_criterion == 'val_loss':
            if val_loss < best_loss:
                best_loss = val_loss
                should_save = True
        else:
            # save by top1
            if best_monitored is None or top1 > best_monitored:
                should_save = True

        if should_save:
            save_path = args.save_prefix + args.save
            try:
                torch.save({'model_state': model.state_dict(), 'epoch': epoch, 'val_loss': val_loss, 'seed': SEED, 'best_epoch': epoch}, save_path)
            except Exception:
                torch.save(model.state_dict(), save_path)
            best_epoch = epoch

        # Early stopping update
        if best_monitored is None:
            best_monitored = monitored_value
            no_improve = 0
        else:
            improved = (monitored_value > best_monitored) if higher_is_better else (monitored_value < best_monitored)
            if improved:
                best_monitored = monitored_value
                no_improve = 0
            else:
                no_improve += 1

        if not args.quiet and (epoch % 20 == 0 or epoch <= 5):
            logger.info(f"Ep {epoch:3d} Loss: {val_loss:.5f} Top1/3/6: {top1:.4f}/{top3:.4f}/{top6:.4f} (mon={monitor}:{monitored_value:.4f})")

        # passo do scheduler (se houver)
        if 'scheduler' in locals() and scheduler is not None:
            try:
                # support ReduceLROnPlateau if configured elsewhere
                if hasattr(scheduler, 'step'):
                    scheduler.step()
            except Exception:
                pass

        # check early stopping
        if patience and no_improve >= patience:
            logger.info(f"Early stopping (no improvement in {patience} epochs). Best {monitor}={best_monitored}")
            break

    # Load checkpoint robustly: support both raw state_dict and wrapped checkpoint dicts
    loaded = torch.load(args.save_prefix + args.save, map_location=device)
    if isinstance(loaded, dict):
        if 'model_state' in loaded:
            state = loaded['model_state']
        elif 'state_dict' in loaded:
            state = loaded['state_dict']
        elif 'model' in loaded and isinstance(loaded['model'], dict):
            state = loaded['model']
        else:
            # fall back to attempting to use the dict directly if it looks like a state_dict
            keys = set(loaded.keys())
            if keys & set(model.state_dict().keys()):
                state = {k: v for k, v in loaded.items() if k in model.state_dict().keys()}
            else:
                # as last resort, try to find a nested dict that looks like a state_dict
                state = None
                for v in loaded.values():
                    if isinstance(v, dict) and (set(v.keys()) & set(model.state_dict().keys())):
                        state = v
                        break
                if state is None:
                    state = loaded  # let load_state_dict attempt it and raise if incompatible
    else:
        state = loaded
    model.load_state_dict(state)
    model.eval()

    # Build evaluation report and export model
    report: Dict[str, Any] = {}
    if 'top1' in locals():
        report['val_topk'] = {'top1': top1, 'top3': top3, 'top6': top6}

    def eval_on_real_sequences_local(model, sequences, seq_len=SEQ_LEN, ks=(1,3,6), max_examples=12):
        hits = {k:0 for k in ks}
        total = 0
        examples: List[Dict[str, Any]] = []
        per_class_hits: Dict[int, int] = {}
        per_class_counts: Dict[int, int] = {}
        top1_conf_sum = 0.0
        # Preserve original device so we don't inadvertently move the main model away from its runtime device
        try:
            original_device = next(model.parameters()).device
        except StopIteration:
            original_device = torch.device('cpu')
        model_cpu = model.to('cpu')
        model_cpu.eval()
        with torch.no_grad():
            for seq in sequences:
                if not seq or len(seq) < seq_len + 1:
                    continue
                x = torch.tensor([seq[:seq_len]], dtype=torch.long)
                logits = model_cpu(x)
                probs = torch.softmax(logits, dim=-1).cpu().numpy().flatten()
                ranked = probs.argsort()[::-1]
                target = seq[seq_len] - 1
                for k in ks:
                    if target in ranked[:k]:
                        hits[k] += 1
                total += 1
                # per-class tracking (1-based levels)
                cls = int(target + 1)
                per_class_counts[cls] = per_class_counts.get(cls, 0) + 1
                if ranked[0] == target:
                    per_class_hits[cls] = per_class_hits.get(cls, 0) + 1
                top1_conf_sum += float(probs[ranked[0]])
                if len(examples) < max_examples:
                    preds = [{'lvl': int(i+1), 'prob': float(probs[i])} for i in ranked[:6]]
                    examples.append({'input': seq[:seq_len], 'target': seq[seq_len], 'preds': preds})
        # Move model back to its original device to avoid surprising the caller
        try:
            model.to(original_device)
        except Exception:
            pass
        accs = {f'top{k}': hits[k]/total for k in ks} if total > 0 else {f'top{k}': None for k in ks}
        accs['avg_top1_confidence'] = (top1_conf_sum / total) if total > 0 else None
        # per-class acc for 1..60 (None if no examples for that class)
        per_class_accs = {str(cls): ((per_class_hits.get(cls, 0) / per_class_counts[cls]) if per_class_counts.get(cls, 0) > 0 else None) for cls in range(1, 61)}
        return accs, examples, per_class_accs

    real_topk, examples, per_class_accs = eval_on_real_sequences_local(model, sequencias_reais, SEQ_LEN)
    report['real_topk'] = real_topk
    report['examples'] = examples
    report['per_class_top1'] = per_class_accs

    # Only print final human-readable predictions when not suppressed by --no-print
    if not args.no_print:
        print("\n" + "═" * 75)
        print("PREVISÕES FINAIS – Escalada da bronca com Transformer Avançado")
        print("═" * 75 + "\n")
        print("Mostrando previsões com probabilidades (top-k) e resumo de gesto:\n")

        for i, seq in enumerate(sequencias_reais, 1):
            previsoes = prever_proxima_sequencia(model, seq, device, TOP_K, return_probs=True)
            print(f"Sequência {i}: {seq}")
            formatted = ", ".join([f"{lvl} ({prob*100:.1f}%)" for lvl, prob in previsoes])
            print(f"Previsão top-{TOP_K}: {formatted}")
            print("-" * 70)
            for lvl, prob in previsoes[:3]:
                print(f"{resumo_gesto(lvl)} — confiança {prob*100:.1f}%")
                if prob > 0.6:
                    # quando a confiança for alta, mostramos o texto completo do gesto
                    print(gesto_do_velho(lvl))
                print("─" * 50)
            print("\n" + "═" * 75 + "\n")

    # Export attempts
    export_report: Dict[str, Optional[str]] = {}
    try:
        example_input = torch.tensor([sequencias_reais[0][:SEQ_LEN]], dtype=torch.long) if sequencias_reais else torch.randint(1, 61, (1, SEQ_LEN), dtype=torch.long)
        model_cpu = model.to('cpu')
        model_cpu.eval()
        ts = torch.jit.trace(model_cpu, example_input)
        ts_path = f"{args.save_prefix}best_model_ts.pt"
        ts.save(ts_path)
        export_report['torchscript'] = ts_path
        logger.info(f"TorchScript salvo em {ts_path}")
    except Exception as e:
        export_report['torchscript'] = None
        logger.warning(f"Falha ao exportar TorchScript: {e}")

    try:
        onnx_path = f"{args.save_prefix}best_model.onnx"
        exported = False

        # Create an ONNX-export-friendly copy where RMSNorm modules are replaced by
        # an equivalent composition of primitive ops (mean, sqrt, div, mul) that
        # export cleanly to ONNX.
        class _ExportRMSNorm(torch.nn.Module):
            def __init__(self, weight: Optional['Tensor'], eps: float = 1e-8):
                super().__init__()
                if weight is not None:
                    self.weight = torch.nn.Parameter(weight.clone().detach())
                else:
                    self.weight = None
                self.eps = float(eps)

            def forward(self, x: 'Tensor') -> 'Tensor':
                # RMS over last dim
                s = (x * x).mean(dim=-1, keepdim=True)
                denom = torch.sqrt(s + self.eps)
                y = x / denom
                if self.weight is not None:
                    w = self.weight.view(*(1,) * (y.dim() - 1), -1)
                    y = y * w
                return y

        def _replace_rmsnorm(mod: torch.nn.Module) -> None:
            for name, child in list(mod.named_children()):
                if isinstance(child, torch.nn.RMSNorm):
                    wt = child.weight.detach() if hasattr(child, 'weight') and child.weight is not None else None
                    eps = child.eps if (hasattr(child, 'eps') and child.eps is not None) else 1e-8
                    mod._modules[name] = _ExportRMSNorm(wt, eps)
                else:
                    _replace_rmsnorm(child)

        import copy
        model_for_onnx = copy.deepcopy(model_cpu)
        _replace_rmsnorm(model_for_onnx)

        for opset in (18,17,11):
            try:
                torch.onnx.export(model_for_onnx, example_input, onnx_path, input_names=['input'], output_names=['logits'], opset_version=opset, dynamic_axes={'input': {0: 'batch'}})
                export_report['onnx'] = onnx_path
                logger.info(f"ONNX salvo em {onnx_path} (opset {opset})")
                exported = True
                break
            except Exception as e:
                logger.warning(f"ONNX export with opset {opset} failed: {e}")
        if not exported:
            export_report['onnx'] = None
    except Exception as e:
        export_report['onnx'] = None
        logger.warning(f"Falha ao exportar ONNX: {e}")

    report['export'] = export_report

    report['meta'] = {
        'save_prefix': args.save_prefix,
        'seed': SEED,
        'epochs': args.epochs,
        'batch_size': args.batch_size,
        'device': str(device),
        'best_epoch': best_epoch,
        'best_val_loss': best_loss,
        'compiled': bool(compiled_success) if 'compiled_success' in locals() else False,
        'compiled_backend': chosen_compile_backend if 'chosen_compile_backend' in locals() else None,
        'timestamp': datetime.now().isoformat()
    }

    try:
        rpt_path = f"{args.save_prefix}evaluation_report.json"
        with open(rpt_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        logger.info(f"Relatório salvo em {rpt_path}")
    except Exception as e:
        logger.warning(f"Falha ao salvar relatório: {e}")

    # Final human-readable predictions (respect --no-print)
    if not args.no_print:
        for i, seq in enumerate(sequencias_reais, 1):
            previsoes = prever_proxima_sequencia(model, seq, device, TOP_K, return_probs=True)
            print(f"Sequência {i}: {seq}")
            formatted = ", ".join([f"{lvl} ({prob*100:.1f}%)" for lvl, prob in previsoes])
            print(f"Previsão top-{TOP_K}: {formatted}")
            print("-" * 70)
            for lvl, prob in previsoes[:3]:
                print(f"{resumo_gesto(lvl)} — confiança {prob*100:.1f}%")
                if prob > 0.6:
                    print(gesto_do_velho(lvl))
                print("─" * 50)
            print("\n" + "═" * 75 + "\n")


if __name__ == "__main__":
    main()