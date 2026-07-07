"""
Análise de burstiness para detecção de IA.
Mede a variação natural do texto — textos humanos alternam ritmos,
textos de IA tendem a ser mais uniformes.
"""
from __future__ import annotations

import math
import re
from config import AI_MIN_SENTENCES_FOR_ANALYSIS


def analyze_burstiness(text: str) -> dict:
    """
    Calcula o burstiness score de um parágrafo.
    Burstiness baixo = texto muito uniforme = possível IA.

    Returns:
        Dict com:
        - score: 0-100 (maior = mais indícios de IA, ou seja, MENOS burstiness)
        - burstiness: valor bruto de burstiness (0-1)
        - signals: sinais detectados
        - metrics: valores individuais
    """
    sentences = _split_sentences(text)

    if len(sentences) < AI_MIN_SENTENCES_FOR_ANALYSIS:
        return {
            "score": 0.0,
            "burstiness": 0.5,
            "signals": ["Poucas frases para análise de burstiness"],
            "metrics": {},
            "limited": True,
        }

    signals = []
    score = 0.0

    # ── 1. Variação no tamanho das frases ──
    sentence_lengths = [len(s.split()) for s in sentences]
    cv_length = _coefficient_of_variation(sentence_lengths)

    # ── 2. Variação na complexidade lexical por frase ──
    complexities = []
    for s in sentences:
        words = re.findall(r"\b[a-zA-ZÀ-ÿ]+\b", s.lower())
        if words:
            avg_word_len = sum(len(w) for w in words) / len(words)
            complexities.append(avg_word_len)
    cv_complexity = _coefficient_of_variation(complexities) if complexities else 0

    # ── 3. Distribuição de pontuação ──
    comma_per_sentence = [s.count(",") for s in sentences]
    cv_commas = _coefficient_of_variation(comma_per_sentence) if comma_per_sentence else 0

    # ── 4. Alternância entre frases curtas e longas ──
    if len(sentence_lengths) >= 3:
        alternation = _calculate_alternation(sentence_lengths)
    else:
        alternation = 0.5

    # ── Combinar métricas de variação ──
    # Burstiness composto (média ponderada das variações)
    burstiness = (
        cv_length * 0.40
        + cv_complexity * 0.20
        + cv_commas * 0.15
        + alternation * 0.25
    )

    # Converter para score de IA (inverso: menos variação = mais IA)
    # burstiness < 0.25 = muito uniforme = alto score de IA
    if burstiness < 0.20:
        score = 85 + (0.20 - burstiness) * 75
        signals.append("Ritmo textual extremamente uniforme")
    elif burstiness < 0.30:
        score = 55 + (0.30 - burstiness) * 300
        signals.append("Pouca variação no ritmo do texto")
    elif burstiness < 0.40:
        score = 25 + (0.40 - burstiness) * 300
        signals.append("Variação moderada no ritmo do texto")
    elif burstiness < 0.55:
        score = max(0, 10 + (0.55 - burstiness) * 100)
    else:
        score = 0  # Boa variação natural

    # Verificação extra: todas as frases com tamanho similar
    if sentence_lengths:
        max_len = max(sentence_lengths)
        min_len = min(sentence_lengths)
        range_ratio = (max_len - min_len) / max(1, max_len)
        if range_ratio < 0.3 and len(sentence_lengths) >= 4:
            score += 15
            signals.append(
                f"Amplitude de frases muito estreita "
                f"({min_len}–{max_len} palavras)"
            )

    score = min(100.0, max(0.0, score))

    metrics = {
        "cv_sentence_length": round(cv_length, 3),
        "cv_word_complexity": round(cv_complexity, 3),
        "cv_commas": round(cv_commas, 3),
        "alternation_score": round(alternation, 3),
        "burstiness_raw": round(burstiness, 3),
        "sentence_lengths": sentence_lengths,
    }

    return {
        "score": score,
        "burstiness": burstiness,
        "signals": signals,
        "metrics": metrics,
        "limited": False,
    }


def _split_sentences(text: str) -> list[str]:
    """Divide texto em frases."""
    sentences = re.split(r"[.!?]+", text)
    return [s.strip() for s in sentences if s.strip() and len(s.split()) >= 3]


def _coefficient_of_variation(values: list[int | float]) -> float:
    """Calcula coeficiente de variação (desvio padrão / média)."""
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    if mean == 0:
        return 0.0
    variance = sum((x - mean) ** 2 for x in values) / (len(values) - 1)
    std = math.sqrt(variance)
    return std / mean


def _calculate_alternation(lengths: list[int]) -> float:
    """
    Calcula quanta alternância existe entre frases curtas e longas.
    Retorna valor de 0 (nenhuma alternância) a 1 (máxima alternância).
    """
    if len(lengths) < 3:
        return 0.5

    mean = sum(lengths) / len(lengths)
    # Classificar cada frase como "curta" ou "longa" relativo à média
    categories = ["short" if l < mean else "long" for l in lengths]

    # Contar mudanças de categoria
    changes = sum(
        1 for i in range(1, len(categories))
        if categories[i] != categories[i - 1]
    )

    # Normalizar: máximo de mudanças possível é len-1
    max_changes = len(categories) - 1
    return changes / max_changes if max_changes > 0 else 0
