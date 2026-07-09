"""
Comparação de similaridade textual usando RapidFuzz.
Detecta cópia direta, reordenação leve, e pequenas alterações.

NOTA: Usa combinação ponderada das métricas em vez de simplesmente
pegar o máximo, para evitar que `token_set_ratio` (que ignora ordem)
inflacione scores em textos com vocabulário temático compartilhado.
"""
from __future__ import annotations

from rapidfuzz import fuzz

from utils.helpers import normalize_text, create_text_windows
from config import SOURCE_WINDOW_SIZE, SOURCE_WINDOW_OVERLAP


def fuzzy_compare(
    paragraph: str,
    source_text: str,
    window_size: int = SOURCE_WINDOW_SIZE,
    overlap: int = SOURCE_WINDOW_OVERLAP,
) -> dict:
    """
    Compara um parágrafo com o texto de uma fonte usando RapidFuzz.
    Divide a fonte em janelas e encontra o melhor match.

    Usa combinação ponderada das métricas para evitar que
    `token_set_ratio` inflacione scores em textos temáticos.

    Args:
        paragraph: Texto do parágrafo original.
        source_text: Texto completo da fonte.
        window_size: Tamanho da janela da fonte (em palavras). Idealmente
            proporcional ao parágrafo, para que `fuzz.ratio` não seja
            penalizado pela diferença de tamanho em caso de cópia literal.
        overlap: Sobreposição entre janelas.

    Returns:
        Dict com:
        - score: melhor score ponderado (0-100)
        - method: métrica dominante
        - best_match: trecho da fonte mais similar
        - details: scores de todas as métricas
    """
    # Normalizar o parágrafo
    norm_paragraph = normalize_text(paragraph)

    # Dividir fonte em janelas
    windows = create_text_windows(
        source_text,
        window_size=window_size,
        overlap=overlap,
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

        # ── Combinação ponderada em vez de max puro ──
        # `ratio` e `partial_ratio` respeitam a ordem das palavras → mais confiáveis
        # `token_set_ratio` e `token_sort_ratio` ignoram ordem → inflam em textos temáticos
        combined = _weighted_combine(scores)

        if combined > best_score:
            best_score = combined
            best_method = _dominant_method(scores)
            best_match = window
            best_details = scores.copy()

    return {
        "score": best_score,
        "method": best_method,
        "best_match": best_match,
        "details": best_details,
    }


def _weighted_combine(scores: dict[str, float]) -> float:
    """
    Calcula score ponderado das métricas fuzzy.

    Lógica:
    - Métricas que respeitam ordem (ratio, partial_ratio) têm peso maior
    - token_set_ratio e token_sort_ratio têm peso menor

    A penalidade por divergência de vocabulário temático é aplicada apenas
    uma vez, no nível do score final (scorer._apply_divergence_discount, que
    compara fuzzy × TF-IDF). Aqui NÃO penalizamos para não descontar duas
    vezes o mesmo sinal.

    Returns:
        Score combinado entre 0-100.
    """
    ratio = scores.get("ratio", 0.0)
    partial = scores.get("partial_ratio", 0.0)
    token_set = scores.get("token_set_ratio", 0.0)
    token_sort = scores.get("token_sort_ratio", 0.0)

    # Pesos: métricas que respeitam ordem > métricas que ignoram ordem
    weighted = (
        ratio * 0.30
        + partial * 0.30
        + token_sort * 0.25
        + token_set * 0.15
    )

    return min(100.0, weighted)


def _dominant_method(scores: dict[str, float]) -> str:
    """Retorna o nome da métrica que mais contribuiu para o score."""
    return max(scores, key=scores.get)  # type: ignore


def shingle_containment(paragraph: str, source_text: str, n: int = 5) -> float:
    """
    Percentual de n-gramas (shingles) do parágrafo que também aparecem na fonte.

    Detecta cópia literal e plágio em mosaico com precisão: mede quantas
    sequências de `n` palavras consecutivas do parágrafo estão presentes em
    QUALQUER lugar da fonte — independente de janelas ou de reordenação de
    frases inteiras.

    Returns:
        Containment de 0 a 100. 0 se o parágrafo for curto demais para formar
        n-gramas.
    """
    para_shingles = _make_shingles(paragraph, n)
    if not para_shingles:
        return 0.0

    source_shingles = _make_shingles(source_text, n)
    if not source_shingles:
        return 0.0

    matched = len(para_shingles & source_shingles)
    return (matched / len(para_shingles)) * 100.0


def _make_shingles(text: str, n: int) -> set[str]:
    """Gera o conjunto de n-gramas de palavras do texto normalizado."""
    words = normalize_text(text).split()
    if len(words) < n:
        return set()
    return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}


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
