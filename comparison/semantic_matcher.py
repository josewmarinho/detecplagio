"""
Comparação de similaridade semântica usando SentenceTransformers.
Detecta paráfrases e similaridade conceitual.
Este módulo é OPCIONAL e pode aumentar o tempo de processamento.
"""
from __future__ import annotations

import logging
from functools import lru_cache

import numpy as np

from utils.helpers import create_text_windows
from config import SEMANTIC_MODEL_NAME, SOURCE_WINDOW_SIZE, SOURCE_WINDOW_OVERLAP

logger = logging.getLogger(__name__)

# Cache do modelo para evitar recarregamento
_model = None


def _get_model():
    """Carrega o modelo de forma lazy e com cache."""
    global _model
    if _model is None:
        try:
            from sentence_transformers import SentenceTransformer
            logger.info(f"Carregando modelo semântico: {SEMANTIC_MODEL_NAME}")
            _model = SentenceTransformer(SEMANTIC_MODEL_NAME)
            logger.info("Modelo semântico carregado com sucesso.")
        except ImportError:
            logger.error(
                "Biblioteca 'sentence-transformers' não encontrada. "
                "Instale com: pip install sentence-transformers"
            )
            return None
        except Exception as e:
            logger.error(f"Erro ao carregar modelo semântico: {e}")
            return None
    return _model


def is_available() -> bool:
    """Verifica se a análise semântica está disponível."""
    try:
        from sentence_transformers import SentenceTransformer
        return True
    except ImportError:
        return False


def semantic_compare(
    paragraph: str,
    source_text: str,
    window_size: int = SOURCE_WINDOW_SIZE,
    overlap: int = SOURCE_WINDOW_OVERLAP,
) -> dict:
    """
    Compara um parágrafo com o texto de uma fonte usando embeddings semânticos.
    Divide a fonte em janelas e encontra o bloco mais conceitualmente similar.

    Args:
        paragraph: Texto do parágrafo original.
        source_text: Texto completo da fonte.
        window_size: Tamanho da janela da fonte (em palavras).
        overlap: Sobreposição entre janelas.

    Returns:
        Dict com:
        - score: melhor score (0-100)
        - best_match: trecho mais similar da fonte
        - available: se o modelo está disponível
    """
    model = _get_model()
    if model is None:
        return {"score": 0.0, "best_match": "", "available": False}

    # Dividir fonte em janelas
    windows = create_text_windows(
        source_text,
        window_size=window_size,
        overlap=overlap,
    )

    valid_windows = [w for w in windows if w.strip()]
    if not valid_windows:
        return {"score": 0.0, "best_match": "", "available": True}

    try:
        # Gerar embeddings
        paragraph_embedding = model.encode([paragraph], convert_to_numpy=True)
        window_embeddings = model.encode(valid_windows, convert_to_numpy=True)

        # Cosine similarity
        similarities = _cosine_similarity(paragraph_embedding, window_embeddings)

        # Encontrar melhor match
        best_idx = np.argmax(similarities)
        best_score = float(similarities[best_idx]) * 100  # converter para 0-100

        return {
            "score": max(0.0, best_score),
            "best_match": valid_windows[best_idx],
            "available": True,
        }

    except Exception as e:
        logger.warning(f"Erro na comparação semântica: {e}")
        return {"score": 0.0, "best_match": "", "available": True}


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Calcula cosine similarity entre um vetor e uma matriz."""
    # Normalizar
    a_norm = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-10)
    b_norm = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-10)
    return (a_norm @ b_norm.T).flatten()
