"""
Análise de perplexidade para detecção de IA (OPCIONAL — modo detalhado).
Usa GPT-2 treinado em português para medir previsibilidade do texto.
Textos de IA tendem a ter perplexidade mais baixa.
"""
from __future__ import annotations

import logging
import math

import torch
import numpy as np

from config import PERPLEXITY_MODEL_NAME, PERPLEXITY_MAX_LENGTH

logger = logging.getLogger(__name__)

# Cache do modelo e tokenizer
_model = None
_tokenizer = None


def _load_model():
    """Carrega GPT-2 PT de forma lazy."""
    global _model, _tokenizer
    if _model is None:
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer

            logger.info(f"Carregando modelo de perplexidade: {PERPLEXITY_MODEL_NAME}")
            _tokenizer = AutoTokenizer.from_pretrained(PERPLEXITY_MODEL_NAME)
            _model = AutoModelForCausalLM.from_pretrained(PERPLEXITY_MODEL_NAME)
            _model.eval()

            # Usar GPU se disponível
            if torch.cuda.is_available():
                _model = _model.cuda()
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                _model = _model.to("mps")

            logger.info("Modelo de perplexidade carregado.")
        except Exception as e:
            logger.error(f"Erro ao carregar modelo de perplexidade: {e}")
            _model = None
            _tokenizer = None
    return _model, _tokenizer


def is_available() -> bool:
    """Verifica se o modelo pode ser carregado."""
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        return True
    except ImportError:
        return False


def analyze_perplexity(text: str) -> dict:
    """
    Calcula a perplexidade do texto usando GPT-2 PT.

    Returns:
        Dict com:
        - score: 0-100 (maior = mais indícios de IA)
        - perplexity: valor bruto de perplexidade
        - signals: sinais detectados
        - available: se o modelo está disponível
    """
    model, tokenizer = _load_model()

    if model is None or tokenizer is None:
        return {
            "score": 0.0,
            "perplexity": None,
            "signals": ["Modelo de perplexidade não disponível"],
            "available": False,
        }

    try:
        ppl = _calculate_perplexity(text, model, tokenizer)

        # Converter perplexidade em score de IA
        # Perplexidade típica de texto humano em PT: 30-150+
        # Perplexidade típica de IA: 10-40
        score = _ppl_to_score(ppl)

        signals = []
        if ppl < 20:
            signals.append(
                f"Perplexidade muito baixa ({ppl:.1f}) — texto altamente previsível"
            )
        elif ppl < 40:
            signals.append(
                f"Perplexidade baixa ({ppl:.1f}) — texto previsível"
            )
        elif ppl < 80:
            signals.append(
                f"Perplexidade moderada ({ppl:.1f}) — faixa intermediária"
            )
        else:
            signals.append(
                f"Perplexidade alta ({ppl:.1f}) — texto com variação natural"
            )

        return {
            "score": score,
            "perplexity": round(ppl, 2),
            "signals": signals,
            "available": True,
        }

    except Exception as e:
        logger.warning(f"Erro ao calcular perplexidade: {e}")
        return {
            "score": 0.0,
            "perplexity": None,
            "signals": [f"Erro no cálculo de perplexidade: {str(e)[:100]}"],
            "available": True,
        }


def _calculate_perplexity(
    text: str, model, tokenizer
) -> float:
    """Calcula perplexidade usando sliding window para textos longos."""
    encodings = tokenizer(text, return_tensors="pt", truncation=False)
    input_ids = encodings.input_ids

    device = next(model.parameters()).device

    max_length = PERPLEXITY_MAX_LENGTH
    stride = max_length // 2  # 50% de sobreposição

    seq_len = input_ids.size(1)

    nlls = []
    prev_end_loc = 0

    for begin_loc in range(0, seq_len, stride):
        end_loc = min(begin_loc + max_length, seq_len)
        trg_len = end_loc - prev_end_loc  # tokens novos nesta janela

        input_chunk = input_ids[:, begin_loc:end_loc].to(device)

        target_ids = input_chunk.clone()
        # Mascarar tokens que já foram processados (overlap)
        target_ids[:, :-trg_len] = -100

        with torch.no_grad():
            outputs = model(input_chunk, labels=target_ids)
            neg_log_likelihood = outputs.loss

        nlls.append(neg_log_likelihood.item() * trg_len)

        prev_end_loc = end_loc
        if end_loc >= seq_len:
            break

    total_tokens = prev_end_loc
    if total_tokens == 0:
        return 100.0  # fallback

    ppl = math.exp(sum(nlls) / total_tokens)
    return ppl


def _ppl_to_score(ppl: float) -> float:
    """
    Converte perplexidade em score de IA (0-100).
    Mapeamento sigmoid-like:
    - PPL < 15 → ~90 (forte indício)
    - PPL 15-30 → ~70 (indício moderado)
    - PPL 30-60 → ~40 (indício leve)
    - PPL 60-100 → ~20 (poucos indícios)
    - PPL > 100 → ~5 (quase nenhum indício)
    """
    if ppl < 5:
        return 95.0
    elif ppl < 15:
        return 80.0 + (15 - ppl) / 10 * 15
    elif ppl < 30:
        return 55.0 + (30 - ppl) / 15 * 25
    elif ppl < 60:
        return 30.0 + (60 - ppl) / 30 * 25
    elif ppl < 100:
        return 10.0 + (100 - ppl) / 40 * 20
    else:
        return max(0.0, 10.0 - (ppl - 100) / 50 * 10)
