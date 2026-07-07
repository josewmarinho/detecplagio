"""
Análise estatística de texto para detecção de IA.
Calcula métricas de uniformidade, diversidade lexical e entropia.
"""
from __future__ import annotations

import math
import re
from collections import Counter

from config import (
    STOPWORDS_PT,
    AI_MIN_SENTENCES_FOR_ANALYSIS,
    AI_BURSTINESS_LOW_THRESHOLD,
    AI_LEXICAL_DIVERSITY_HIGH,
    AI_LEXICAL_DIVERSITY_LOW,
)


def analyze_statistical(text: str) -> dict:
    """
    Calcula métricas estatísticas de um parágrafo.

    Returns:
        Dict com:
        - score: 0-100 (maior = mais indícios de IA)
        - metrics: dict com valores individuais
        - signals: list de sinais detectados
    """
    sentences = _split_sentences(text)
    words = re.findall(r"\b[a-zA-ZÀ-ÿ]+\b", text.lower())

    if len(sentences) < AI_MIN_SENTENCES_FOR_ANALYSIS or len(words) < 20:
        return {
            "score": 0.0,
            "metrics": {},
            "signals": ["Parágrafo muito curto para análise estatística confiável"],
            "limited": True,
        }

    # ── Métricas de tamanho das frases ──
    sentence_lengths = [len(s.split()) for s in sentences]
    avg_sentence_len = sum(sentence_lengths) / len(sentence_lengths)
    std_sentence_len = _std_dev(sentence_lengths)
    cv_sentence_len = std_sentence_len / avg_sentence_len if avg_sentence_len > 0 else 0

    # ── Diversidade lexical (Type-Token Ratio) ──
    content_words = [w for w in words if w not in STOPWORDS_PT and len(w) > 2]
    ttr = len(set(content_words)) / len(content_words) if content_words else 0

    # ── Entropia de Shannon ──
    word_freq = Counter(words)
    total = len(words)
    entropy = -sum(
        (count / total) * math.log2(count / total)
        for count in word_freq.values()
        if count > 0
    )
    # Normalizar entropia (dividir pelo máximo teórico)
    max_entropy = math.log2(len(word_freq)) if len(word_freq) > 1 else 1
    normalized_entropy = entropy / max_entropy if max_entropy > 0 else 0

    # ── Proporção de palavras únicas vs repetidas ──
    unique_ratio = len(set(words)) / len(words) if words else 0

    # ── Score composto ──
    score = 0.0
    signals = []

    # Frases muito uniformes (baixo CV)
    if cv_sentence_len < AI_BURSTINESS_LOW_THRESHOLD:
        uniformity_score = (1 - cv_sentence_len / AI_BURSTINESS_LOW_THRESHOLD) * 40
        score += uniformity_score
        signals.append(
            f"Frases com tamanho muito uniforme (variação: {cv_sentence_len:.2f})"
        )

    # Diversidade lexical suspeitamente alta
    if ttr > AI_LEXICAL_DIVERSITY_HIGH:
        div_score = (ttr - AI_LEXICAL_DIVERSITY_HIGH) / (1 - AI_LEXICAL_DIVERSITY_HIGH) * 20
        score += div_score
        signals.append(
            f"Diversidade lexical muito alta (TTR: {ttr:.2f})"
        )

    # Entropia baixa (texto previsível)
    if normalized_entropy < 0.75:
        entropy_score = (1 - normalized_entropy / 0.75) * 25
        score += entropy_score
        signals.append(
            f"Baixa entropia textual — texto previsível (entropia: {normalized_entropy:.2f})"
        )

    # Média de palavras por frase muito consistente (sinal de IA)
    if 15 <= avg_sentence_len <= 25 and cv_sentence_len < 0.35:
        score += 15
        signals.append(
            f"Tamanho médio de frases típico de IA ({avg_sentence_len:.0f} palavras, "
            f"pouca variação)"
        )

    score = min(100.0, max(0.0, score))

    metrics = {
        "avg_sentence_length": round(avg_sentence_len, 1),
        "std_sentence_length": round(std_sentence_len, 1),
        "cv_sentence_length": round(cv_sentence_len, 3),
        "sentence_count": len(sentences),
        "word_count": len(words),
        "type_token_ratio": round(ttr, 3),
        "entropy": round(entropy, 3),
        "normalized_entropy": round(normalized_entropy, 3),
        "unique_word_ratio": round(unique_ratio, 3),
    }

    return {
        "score": score,
        "metrics": metrics,
        "signals": signals,
        "limited": False,
    }


def _split_sentences(text: str) -> list[str]:
    """Divide texto em frases usando pontuação."""
    sentences = re.split(r"[.!?]+", text)
    return [s.strip() for s in sentences if s.strip() and len(s.split()) >= 3]


def _std_dev(values: list[int | float]) -> float:
    """Calcula desvio padrão."""
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    variance = sum((x - mean) ** 2 for x in values) / (len(values) - 1)
    return math.sqrt(variance)
