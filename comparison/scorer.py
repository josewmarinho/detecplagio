"""
Módulo de cálculo do score final ponderado.
Combina fuzzy matching, TF-IDF e similaridade semântica (opcional).

Inclui desconto por divergência entre métricas (vocabulário temático)
e por parágrafos de metodologia (similaridade esperada).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from comparison.fuzzy_matcher import fuzzy_compare, shingle_containment
from comparison.tfidf_matcher import tfidf_compare
from comparison.semantic_matcher import semantic_compare
from utils.helpers import classify_risk, risk_label, risk_icon, truncate_text
from config import (
    WEIGHT_FUZZY_WITH_SEMANTIC,
    WEIGHT_TFIDF_WITH_SEMANTIC,
    WEIGHT_SEMANTIC,
    WEIGHT_FUZZY_WITHOUT_SEMANTIC,
    WEIGHT_TFIDF_WITHOUT_SEMANTIC,
)


@dataclass
class ComparisonResult:
    """Resultado da comparação de um parágrafo com uma fonte."""
    url: str = ""
    title: str = ""
    final_score: float = 0.0
    fuzzy_score: float = 0.0
    tfidf_score: float = 0.0
    semantic_score: float = 0.0
    containment_score: float = 0.0
    fuzzy_method: str = ""
    best_match_text: str = ""
    risk_key: str = "low"
    risk_label: str = "Baixo risco"
    risk_icon: str = "✅"
    similarity_type: str = ""
    recommendation: str = ""
    from_snippet: bool = False


@dataclass
class ParagraphAnalysis:
    """Análise completa de um parágrafo."""
    paragraph_index: int
    paragraph_text: str
    page: int | None
    word_count: int
    best_result: ComparisonResult | None = None
    all_results: list[ComparisonResult] = field(default_factory=list)
    was_analyzed: bool = False
    sources_checked: int = 0  # nº de fontes efetivamente comparadas (0 = não verificado)


def score_paragraph_against_source(
    paragraph: str,
    source_text: str,
    source_url: str,
    source_title: str,
    use_semantic: bool = False,
) -> ComparisonResult:
    """
    Calcula o score final de um parágrafo contra uma fonte.

    Args:
        paragraph: Texto do parágrafo.
        source_text: Texto da fonte.
        source_url: URL da fonte.
        source_title: Título da fonte.
        use_semantic: Se deve usar análise semântica.

    Returns:
        ComparisonResult com todos os scores e classificação.
    """
    result = ComparisonResult(url=source_url, title=source_title)

    # Janela proporcional ao parágrafo: evita que `fuzz.ratio` seja diluído
    # por janelas muito maiores que o trecho copiado (distorção de tamanho).
    para_words = len(paragraph.split())
    window_size = max(60, min(250, int(para_words * 1.5)))
    overlap = window_size // 3

    # 1. Fuzzy matching
    fuzzy_result = fuzzy_compare(
        paragraph, source_text, window_size=window_size, overlap=overlap
    )
    result.fuzzy_score = fuzzy_result["score"]
    result.fuzzy_method = fuzzy_result["method"]
    best_match = fuzzy_result["best_match"]
    partial_ratio = fuzzy_result.get("details", {}).get("partial_ratio", 0.0)

    # 2. TF-IDF
    tfidf_result = tfidf_compare(
        paragraph, source_text, window_size=window_size, overlap=overlap
    )
    result.tfidf_score = tfidf_result["score"]
    if tfidf_result["score"] > fuzzy_result["score"]:
        best_match = tfidf_result["best_match"]

    # 3. Semântica (opcional)
    if use_semantic:
        semantic_result = semantic_compare(
            paragraph, source_text, window_size=window_size, overlap=overlap
        )
        result.semantic_score = semantic_result["score"]
        if semantic_result["score"] > max(fuzzy_result["score"], tfidf_result["score"]):
            best_match = semantic_result.get("best_match", best_match)

        # Score ponderado com semântica
        result.final_score = (
            result.fuzzy_score * WEIGHT_FUZZY_WITH_SEMANTIC
            + result.tfidf_score * WEIGHT_TFIDF_WITH_SEMANTIC
            + result.semantic_score * WEIGHT_SEMANTIC
        )
    else:
        # Score ponderado sem semântica
        result.final_score = (
            result.fuzzy_score * WEIGHT_FUZZY_WITHOUT_SEMANTIC
            + result.tfidf_score * WEIGHT_TFIDF_WITHOUT_SEMANTIC
        )

    # ── Containment de shingles (cópia literal / mosaico) ──
    result.containment_score = shingle_containment(paragraph, source_text, n=5)

    # ── Override de cópia forte ──
    # Se o trecho aparece quase literalmente na fonte (partial_ratio alto) ou
    # a maioria dos seus 5-gramas está na fonte (containment alto), isso É
    # cópia — o score deve refletir isso e NÃO sofrer os descontos de
    # divergência/metodologia, que só fazem sentido para semelhança temática.
    is_strong_copy = partial_ratio >= 90 or result.containment_score >= 60

    if is_strong_copy:
        result.final_score = max(
            result.final_score, partial_ratio, result.containment_score
        )
    else:
        # ── Desconto por divergência entre fuzzy e TF-IDF ──
        # Se fuzzy é alto mas TF-IDF é baixo, indica vocabulário compartilhado
        # (mesmas palavras isoladas) mas sem frases copiadas → não é plágio real
        result.final_score = _apply_divergence_discount(result)

        # ── Desconto por parágrafo de metodologia ──
        result.final_score = _apply_methodology_discount(result.final_score, paragraph)

    # Limitar score entre 0 e 100
    result.final_score = max(0.0, min(100.0, result.final_score))

    # Guardar melhor trecho
    result.best_match_text = truncate_text(best_match, max_chars=500)

    # Classificar risco
    result.risk_key = classify_risk(result.final_score)
    result.risk_label = risk_label(result.risk_key)
    result.risk_icon = risk_icon(result.risk_key)

    # Determinar tipo de similaridade
    result.similarity_type = _determine_similarity_type(result)

    # Gerar recomendação
    result.recommendation = _generate_recommendation(result)

    return result


def _apply_divergence_discount(result: ComparisonResult) -> float:
    """
    Aplica desconto quando há grande divergência entre fuzzy e TF-IDF.

    Se fuzzy é alto mas TF-IDF é baixo (diferença > 20 pontos),
    isso indica que as mesmas PALAVRAS existem em ambos os textos
    mas NÃO as mesmas FRASES → vocabulário temático, não cópia.

    Penalidade: reduz score final em até 15 pontos.
    """
    score = result.final_score
    diff = result.fuzzy_score - result.tfidf_score

    if diff > 20:
        # Penalidade proporcional à divergência
        penalty = min((diff - 20) * 0.3, 15)
        score = max(0.0, score - penalty)

    return score


def _apply_methodology_discount(score: float, paragraph: str) -> float:
    """
    Aplica desconto para parágrafos de metodologia.

    Textos metodológicos usam vocabulário padronizado ("revisão bibliográfica",
    "critérios de inclusão", "coleta de dados"), então a similaridade com
    fontes é esperada e NÃO indica plágio.

    Desconto: reduz em 20% do score se detectado como metodologia.
    """
    try:
        from report.llm_report import detect_methodology_paragraph
        is_methodology, _ = detect_methodology_paragraph(paragraph)
        if is_methodology:
            score = score * 0.80  # reduz 20%
    except ImportError:
        pass

    return score


def _determine_similarity_type(result: ComparisonResult) -> str:
    """Determina o tipo de similaridade detectada."""
    if result.containment_score >= 60:
        return "Trechos idênticos à fonte (sequências de palavras copiadas)"
    if result.fuzzy_score >= 85:
        return "Cópia direta ou com alterações mínimas"
    elif result.fuzzy_score >= 70:
        return "Cópia com pequenas alterações"
    elif result.fuzzy_score >= 50 and result.tfidf_score >= 50:
        return "Texto muito semelhante à fonte"
    elif result.semantic_score >= 70 and result.fuzzy_score < 50:
        return "Possível paráfrase (mesma ideia, palavras diferentes)"
    elif result.tfidf_score >= 60:
        return "Vocabulário muito similar à fonte"
    elif result.final_score >= 40:
        return "Alguma semelhança com a fonte"
    else:
        return "Baixa semelhança"


def _generate_recommendation(result: ComparisonResult) -> str:
    """Gera uma recomendação com base no resultado."""
    if result.risk_key == "high":
        return (
            "Este trecho possui alta similaridade com a fonte encontrada. "
            "Reescreva o parágrafo com suas próprias palavras e cite a fonte "
            "caso a ideia tenha sido retirada dela."
        )
    elif result.risk_key == "possible":
        return (
            "Este trecho apresenta similaridade considerável com a fonte. "
            "Revise o parágrafo, considere reescrever e adicione a referência "
            "adequada se o conteúdo foi inspirado nesta fonte."
        )
    elif result.risk_key == "attention":
        return (
            "Há alguma semelhança com a fonte encontrada. "
            "Verifique se o trecho precisa de citação ou se a semelhança "
            "é coincidência por uso de terminologia comum."
        )
    else:
        return (
            "Nenhuma similaridade significativa detectada com fontes online."
        )
