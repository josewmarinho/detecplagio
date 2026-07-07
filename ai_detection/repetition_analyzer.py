"""
Análise de repetição semântica para detecção de IA.
Detecta redundância — frases que dizem a mesma coisa com palavras diferentes.
Reutiliza o modelo SentenceTransformers já carregado pelo detector de plágio.
"""
from __future__ import annotations

import re
import logging

import numpy as np

from config import AI_REPETITION_SIMILARITY_THRESHOLD, AI_MIN_SENTENCES_FOR_ANALYSIS

logger = logging.getLogger(__name__)


def analyze_repetition(text: str, use_semantic: bool = False) -> dict:
    """
    Detecta repetição semântica dentro de um parágrafo.

    Se use_semantic=True, usa embeddings do SentenceTransformers.
    Caso contrário, usa sobreposição vocabular simples (Jaccard).

    Returns:
        Dict com:
        - score: 0-100
        - signals: sinais detectados
        - metrics: valores individuais
    """
    sentences = _split_sentences(text)

    if len(sentences) < AI_MIN_SENTENCES_FOR_ANALYSIS:
        return {
            "score": 0.0,
            "signals": ["Poucas frases para análise de repetição"],
            "metrics": {},
            "limited": True,
        }

    if use_semantic:
        return _semantic_repetition(sentences)
    else:
        return _lexical_repetition(sentences)


def _lexical_repetition(sentences: list[str]) -> dict:
    """Repetição baseada em sobreposição vocabular (Jaccard similarity)."""
    signals = []

    # Calcular Jaccard entre todos os pares de frases
    word_sets = []
    for s in sentences:
        words = set(re.findall(r"\b[a-zA-ZÀ-ÿ]{3,}\b", s.lower()))
        word_sets.append(words)

    similarities = []
    high_sim_pairs = 0
    total_pairs = 0

    for i in range(len(word_sets)):
        for j in range(i + 1, len(word_sets)):
            if not word_sets[i] or not word_sets[j]:
                continue
            jaccard = len(word_sets[i] & word_sets[j]) / len(word_sets[i] | word_sets[j])
            similarities.append(jaccard)
            total_pairs += 1
            if jaccard > 0.5:
                high_sim_pairs += 1

    if not similarities:
        return {"score": 0.0, "signals": [], "metrics": {}, "limited": True}

    avg_similarity = sum(similarities) / len(similarities)
    max_similarity = max(similarities)
    high_sim_ratio = high_sim_pairs / total_pairs if total_pairs > 0 else 0

    # Score
    score = 0.0
    if avg_similarity > 0.4:
        score += (avg_similarity - 0.4) * 100
        signals.append(
            f"Alta sobreposição vocabular entre frases (média: {avg_similarity:.2f})"
        )
    if high_sim_ratio > 0.3:
        score += high_sim_ratio * 30
        signals.append(
            f"{high_sim_pairs} pares de frases com vocabulário muito similar"
        )
    if max_similarity > 0.6:
        score += 15
        signals.append("Frases possivelmente redundantes detectadas")

    score = min(100.0, max(0.0, score))

    metrics = {
        "avg_jaccard_similarity": round(avg_similarity, 3),
        "max_jaccard_similarity": round(max_similarity, 3),
        "high_similarity_pairs": high_sim_pairs,
        "total_pairs": total_pairs,
        "high_sim_ratio": round(high_sim_ratio, 3),
        "method": "lexical",
    }

    return {"score": score, "signals": signals, "metrics": metrics, "limited": False}


def _semantic_repetition(sentences: list[str]) -> dict:
    """Repetição baseada em embeddings semânticos."""
    signals = []

    try:
        from comparison.semantic_matcher import _get_model
        model = _get_model()
        if model is None:
            return _lexical_repetition(sentences)  # fallback

        embeddings = model.encode(sentences, convert_to_numpy=True)

        # Normalizar
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-10
        normalized = embeddings / norms

        # Matriz de similaridade
        sim_matrix = normalized @ normalized.T

        # Extrair triângulo superior (sem diagonal)
        similarities = []
        high_sim_pairs = 0
        total_pairs = 0

        for i in range(len(sentences)):
            for j in range(i + 1, len(sentences)):
                sim = float(sim_matrix[i, j])
                similarities.append(sim)
                total_pairs += 1
                if sim > AI_REPETITION_SIMILARITY_THRESHOLD:
                    high_sim_pairs += 1

        if not similarities:
            return {"score": 0.0, "signals": [], "metrics": {}, "limited": True}

        avg_similarity = sum(similarities) / len(similarities)
        max_similarity = max(similarities)
        high_sim_ratio = high_sim_pairs / total_pairs if total_pairs > 0 else 0

        # Score
        score = 0.0
        if avg_similarity > 0.6:
            score += (avg_similarity - 0.6) * 120
            signals.append(
                f"Alta similaridade semântica entre frases do mesmo parágrafo "
                f"(média: {avg_similarity:.2f})"
            )
        if high_sim_ratio > 0.2:
            score += high_sim_ratio * 40
            signals.append(
                f"{high_sim_pairs} pares de frases semanticamente redundantes"
            )
        if max_similarity > AI_REPETITION_SIMILARITY_THRESHOLD:
            score += 15
            signals.append("Frases com significado muito semelhante detectadas")

        score = min(100.0, max(0.0, score))

        metrics = {
            "avg_semantic_similarity": round(avg_similarity, 3),
            "max_semantic_similarity": round(max_similarity, 3),
            "high_similarity_pairs": high_sim_pairs,
            "total_pairs": total_pairs,
            "high_sim_ratio": round(high_sim_ratio, 3),
            "method": "semantic",
        }

        return {"score": score, "signals": signals, "metrics": metrics, "limited": False}

    except Exception as e:
        logger.warning(f"Erro na análise semântica de repetição: {e}")
        return _lexical_repetition(sentences)  # fallback


def _split_sentences(text: str) -> list[str]:
    """Divide texto em frases."""
    sentences = re.split(r"[.!?]+", text)
    return [s.strip() for s in sentences if s.strip() and len(s.split()) >= 3]
