"""
Comparação de similaridade textual usando RapidFuzz.
Detecta cópia direta, reordenação leve, e pequenas alterações.
"""
from __future__ import annotations

from rapidfuzz import fuzz

from utils.helpers import normalize_text, create_text_windows
from config import SOURCE_WINDOW_SIZE, SOURCE_WINDOW_OVERLAP


def fuzzy_compare(paragraph: str, source_text: str) -> dict:
    """
    Compara um parágrafo com o texto de uma fonte usando RapidFuzz.
    Divide a fonte em janelas e encontra o melhor match.

    Args:
        paragraph: Texto do parágrafo original.
        source_text: Texto completo da fonte.

    Returns:
        Dict com:
        - score: melhor score (0-100)
        - method: métrica que gerou o melhor score
        - best_match: trecho da fonte mais similar
        - details: scores de todas as métricas
    """
    # Normalizar o parágrafo
    norm_paragraph = normalize_text(paragraph)

    # Dividir fonte em janelas
    windows = create_text_windows(
        source_text,
        window_size=SOURCE_WINDOW_SIZE,
        overlap=SOURCE_WINDOW_OVERLAP,
    )

    best_score = 0.0
    best_method = ""
    best_match = ""
    best_details: dict[str, float] = {}

    for window in windows:
        norm_window = normalize_text(window)

        if not norm_window:
            continue

        # Calcular diversas métricas
        scores = {
            "token_set_ratio": fuzz.token_set_ratio(norm_paragraph, norm_window),
            "partial_ratio": fuzz.partial_ratio(norm_paragraph, norm_window),
            "ratio": fuzz.ratio(norm_paragraph, norm_window),
            "token_sort_ratio": fuzz.token_sort_ratio(norm_paragraph, norm_window),
        }

        # O melhor score entre as métricas para esta janela
        max_metric = max(scores, key=scores.get)  # type: ignore
        max_score = scores[max_metric]

        if max_score > best_score:
            best_score = max_score
            best_method = max_metric
            best_match = window
            best_details = scores.copy()

    return {
        "score": best_score,
        "method": best_method,
        "best_match": best_match,
        "details": best_details,
    }


def quick_fuzzy_check(paragraph: str, snippet: str) -> float:
    """
    Comparação rápida entre parágrafo e snippet de busca.
    Útil para pré-filtragem antes de baixar a página.

    Args:
        paragraph: Texto do parágrafo.
        snippet: Snippet retornado pela busca.

    Returns:
        Score de 0-100.
    """
    norm_p = normalize_text(paragraph)
    norm_s = normalize_text(snippet)

    if not norm_s:
        return 0.0

    return fuzz.token_set_ratio(norm_p, norm_s)
