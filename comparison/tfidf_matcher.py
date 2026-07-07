"""
Comparação de similaridade usando TF-IDF + Cosine Similarity.
Detecta sobreposição vocabular e modificações parciais.
"""
from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from utils.helpers import normalize_text, create_text_windows
from config import SOURCE_WINDOW_SIZE, SOURCE_WINDOW_OVERLAP


def tfidf_compare(paragraph: str, source_text: str) -> dict:
    """
    Compara um parágrafo com o texto de uma fonte usando TF-IDF.
    Divide a fonte em janelas e encontra o bloco mais similar.

    Args:
        paragraph: Texto do parágrafo original.
        source_text: Texto completo da fonte.

    Returns:
        Dict com:
        - score: melhor score (0-100)
        - best_match: trecho mais similar da fonte
    """
    # Normalizar
    norm_paragraph = normalize_text(paragraph)

    # Dividir fonte em janelas
    windows = create_text_windows(
        source_text,
        window_size=SOURCE_WINDOW_SIZE,
        overlap=SOURCE_WINDOW_OVERLAP,
    )

    norm_windows = [normalize_text(w) for w in windows]
    # Filtrar janelas vazias
    valid = [(w, nw) for w, nw in zip(windows, norm_windows) if nw.strip()]

    if not valid:
        return {"score": 0.0, "best_match": ""}

    windows_orig, windows_norm = zip(*valid)

    # Criar corpus: parágrafo + todas as janelas
    corpus = [norm_paragraph] + list(windows_norm)

    try:
        vectorizer = TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 2),
            min_df=1,
        )
        tfidf_matrix = vectorizer.fit_transform(corpus)

        # Cosine similarity entre o parágrafo (index 0) e cada janela
        similarities = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:]).flatten()

        # Encontrar o melhor match
        best_idx = similarities.argmax()
        best_score = float(similarities[best_idx]) * 100  # converter para 0-100

        return {
            "score": best_score,
            "best_match": windows_orig[best_idx],
        }

    except Exception:
        return {"score": 0.0, "best_match": ""}
