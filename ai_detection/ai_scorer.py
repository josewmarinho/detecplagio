"""
Combinador de scores de IA.
Reúne resultados de todos os analisadores e gera score final + explicação.
Suporta modo acadêmico com pesos recalibrados para textos formais/científicos.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ai_detection.statistical_analyzer import analyze_statistical
from ai_detection.stylometric_analyzer import analyze_stylometric
from ai_detection.burstiness_analyzer import analyze_burstiness
from ai_detection.repetition_analyzer import analyze_repetition
from ai_detection.specificity_analyzer import analyze_specificity
from config import (
    # Pesos normais
    AI_WEIGHT_STATISTICAL,
    AI_WEIGHT_STYLOMETRIC,
    AI_WEIGHT_BURSTINESS,
    AI_WEIGHT_GENERIC_PHRASES,
    AI_WEIGHT_REPETITION,
    AI_WEIGHT_PERPLEXITY,
    AI_WEIGHT_STATISTICAL_PPL,
    AI_WEIGHT_STYLOMETRIC_PPL,
    AI_WEIGHT_BURSTINESS_PPL,
    AI_WEIGHT_GENERIC_PHRASES_PPL,
    AI_WEIGHT_REPETITION_PPL,
    # Pesos acadêmicos
    AI_ACADEMIC_WEIGHT_STATISTICAL,
    AI_ACADEMIC_WEIGHT_STYLOMETRIC,
    AI_ACADEMIC_WEIGHT_BURSTINESS,
    AI_ACADEMIC_WEIGHT_SPECIFICITY,
    AI_ACADEMIC_WEIGHT_REPETITION,
    AI_ACADEMIC_WEIGHT_PERPLEXITY_PPL,
    AI_ACADEMIC_WEIGHT_STATISTICAL_PPL,
    AI_ACADEMIC_WEIGHT_STYLOMETRIC_PPL,
    AI_ACADEMIC_WEIGHT_BURSTINESS_PPL,
    AI_ACADEMIC_WEIGHT_SPECIFICITY_PPL,
    AI_ACADEMIC_WEIGHT_REPETITION_PPL,
    # Classificação
    AI_RISK_THRESHOLDS,
    AI_RISK_LABELS,
    AI_RISK_COLORS,
    AI_RISK_ICONS,
)


@dataclass
class AIAnalysisResult:
    """Resultado da análise de IA de um parágrafo."""
    ai_score: float = 0.0
    risk_key: str = "ai_low"
    risk_label: str = "Poucos indícios"
    risk_color: str = "#2ecc71"
    risk_icon: str = "✅"
    signals: list[str] = field(default_factory=list)
    explanation: str = ""
    recommendation: str = ""
    # Scores individuais
    statistical_score: float = 0.0
    stylometric_score: float = 0.0
    burstiness_score: float = 0.0
    repetition_score: float = 0.0
    specificity_score: float = 0.0
    perplexity_score: float = 0.0
    perplexity_value: float | None = None
    # Detalhes
    found_phrases: list[str] = field(default_factory=list)
    found_phrases_strong: int = 0
    found_phrases_mild: int = 0
    citation_count: int = 0
    data_count: int = 0
    specificity: float = 0.0
    limited: bool = False
    academic_mode: bool = False


def analyze_paragraph_ai(
    text: str,
    use_perplexity: bool = False,
    use_semantic: bool = False,
    academic_mode: bool = False,
) -> AIAnalysisResult:
    """
    Analisa um parágrafo para sinais de IA.

    Args:
        text: Texto do parágrafo.
        use_perplexity: Se deve usar análise de perplexidade (modo detalhado).
        use_semantic: Se deve usar embeddings para repetição.
        academic_mode: Se True, calibra para texto acadêmico/científico.
    """
    result = AIAnalysisResult()
    result.academic_mode = academic_mode
    all_signals: list[str] = []

    # ── 1. Análise estatística ──
    stat = analyze_statistical(text)
    result.statistical_score = stat["score"]
    all_signals.extend(stat.get("signals", []))

    if stat.get("limited"):
        result.limited = True

    # ── 2. Análise estilométrica (com modo acadêmico) ──
    style = analyze_stylometric(text, academic_mode=academic_mode)
    result.stylometric_score = style["score"]
    all_signals.extend(style.get("signals", []))
    result.found_phrases = style.get("found_phrases", [])
    result.found_phrases_strong = style.get("metrics", {}).get("generic_phrases_strong", 0)
    result.found_phrases_mild = style.get("metrics", {}).get("generic_phrases_mild", 0)

    # ── 3. Burstiness ──
    burst = analyze_burstiness(text)
    result.burstiness_score = burst["score"]

    if academic_mode:
        # Reduzir score de burstiness — textos acadêmicos são mais uniformes
        result.burstiness_score = result.burstiness_score * 0.7
    all_signals.extend(burst.get("signals", []))

    # ── 4. Repetição ──
    rep = analyze_repetition(text, use_semantic=use_semantic)
    result.repetition_score = rep["score"]
    all_signals.extend(rep.get("signals", []))

    # ── 5. Especificidade (citações, dados, referências) ──
    spec = analyze_specificity(text)
    result.specificity_score = spec["score"]
    result.specificity = spec.get("specificity", 0)
    result.citation_count = spec.get("metrics", {}).get("citation_count", 0)
    result.data_count = spec.get("metrics", {}).get("data_count", 0)
    all_signals.extend(spec.get("signals", []))

    # ── 6. Perplexidade (opcional) ──
    if use_perplexity:
        from ai_detection.perplexity_analyzer import analyze_perplexity
        ppl = analyze_perplexity(text)
        result.perplexity_score = ppl["score"]
        result.perplexity_value = ppl.get("perplexity")

        if academic_mode and result.perplexity_value is not None:
            # Textos acadêmicos têm PPL naturalmente mais baixa
            # Recalibrar: subtrair 15 pontos do score
            result.perplexity_score = max(0, result.perplexity_score - 15)

        if ppl.get("available"):
            all_signals.extend(ppl.get("signals", []))

    # ── Calcular score final ──
    if academic_mode:
        if use_perplexity and result.perplexity_value is not None:
            result.ai_score = (
                result.perplexity_score * AI_ACADEMIC_WEIGHT_PERPLEXITY_PPL
                + result.statistical_score * AI_ACADEMIC_WEIGHT_STATISTICAL_PPL
                + result.stylometric_score * AI_ACADEMIC_WEIGHT_STYLOMETRIC_PPL
                + result.burstiness_score * AI_ACADEMIC_WEIGHT_BURSTINESS_PPL
                + result.specificity_score * AI_ACADEMIC_WEIGHT_SPECIFICITY_PPL
                + result.repetition_score * AI_ACADEMIC_WEIGHT_REPETITION_PPL
            )
        else:
            result.ai_score = (
                result.statistical_score * AI_ACADEMIC_WEIGHT_STATISTICAL
                + result.stylometric_score * AI_ACADEMIC_WEIGHT_STYLOMETRIC
                + result.burstiness_score * AI_ACADEMIC_WEIGHT_BURSTINESS
                + result.specificity_score * AI_ACADEMIC_WEIGHT_SPECIFICITY
                + result.repetition_score * AI_ACADEMIC_WEIGHT_REPETITION
            )
    else:
        if use_perplexity and result.perplexity_value is not None:
            # AI_WEIGHT_GENERIC_PHRASES_PPL pondera a especificidade (mesma
            # convenção do caminho sem perplexidade). Sem este termo os pesos
            # somavam apenas 0,90 e a especificidade era ignorada.
            result.ai_score = (
                result.perplexity_score * AI_WEIGHT_PERPLEXITY
                + result.statistical_score * AI_WEIGHT_STATISTICAL_PPL
                + result.stylometric_score * AI_WEIGHT_STYLOMETRIC_PPL
                + result.burstiness_score * AI_WEIGHT_BURSTINESS_PPL
                + result.specificity_score * AI_WEIGHT_GENERIC_PHRASES_PPL
                + result.repetition_score * AI_WEIGHT_REPETITION_PPL
            )
        else:
            result.ai_score = (
                result.statistical_score * AI_WEIGHT_STATISTICAL
                + result.stylometric_score * AI_WEIGHT_STYLOMETRIC
                + result.burstiness_score * AI_WEIGHT_BURSTINESS
                + result.specificity_score * AI_WEIGHT_GENERIC_PHRASES
                + result.repetition_score * AI_WEIGHT_REPETITION
            )

    result.ai_score = max(0.0, min(100.0, result.ai_score))

    # ── Classificar risco ──
    result.risk_key = _classify_ai_risk(result.ai_score)
    result.risk_label = AI_RISK_LABELS.get(result.risk_key, "Poucos indícios")
    result.risk_color = AI_RISK_COLORS.get(result.risk_key, "#2ecc71")
    result.risk_icon = AI_RISK_ICONS.get(result.risk_key, "✅")

    result.signals = [s for s in all_signals if s]

    # ── Gerar explicação ──
    result.explanation = _generate_explanation(result)
    result.recommendation = _generate_recommendation(result)

    return result


def _classify_ai_risk(score: float) -> str:
    """Classifica o risco de IA com base no score."""
    if score >= 70:
        return "ai_high"
    elif score >= 50:
        return "ai_moderate"
    elif score >= 30:
        return "ai_mild"
    return "ai_low"


def _generate_explanation(result: AIAnalysisResult) -> str:
    """Gera explicação textual baseada nos sinais detectados."""
    academic_note = (
        " (análise calibrada para contexto acadêmico)"
        if result.academic_mode else ""
    )

    if result.limited:
        return (
            "O parágrafo é curto demais para uma análise de IA confiável. "
            "Poucos sinais puderam ser avaliados."
        )

    if result.ai_score < 30:
        base = (
            "Este parágrafo não apresenta padrões significativos "
            "comumente associados a textos gerados por IA"
        )
        if result.citation_count > 0:
            base += f". Contém {result.citation_count} citação(ões) acadêmica(s)"
        return base + academic_note + "."

    elif result.ai_score < 50:
        signals_text = "; ".join(result.signals[:3]) if result.signals else ""
        return (
            f"Este parágrafo apresenta alguns padrões leves "
            f"que podem ser encontrados em textos gerados por IA: {signals_text}. "
            f"No entanto, esses padrões também ocorrem em textos humanos formais"
            f"{academic_note}."
        )
    elif result.ai_score < 70:
        signals_text = "; ".join(result.signals[:4]) if result.signals else ""
        return (
            f"Este parágrafo possui características frequentemente associadas "
            f"a textos gerados por IA: {signals_text}. "
            f"Isso não prova uso de IA, mas indica que o trecho merece revisão humana"
            f"{academic_note}."
        )
    else:
        signals_text = "; ".join(result.signals[:5]) if result.signals else ""
        return (
            f"Este parágrafo apresenta múltiplos indícios estatísticos e estilísticos "
            f"compatíveis com texto gerado por modelos de linguagem: {signals_text}. "
            f"Recomenda-se revisão cuidadosa{academic_note}. "
            f"Lembre-se que esta análise pode estar incorreta — "
            f"textos acadêmicos formais podem gerar falsos positivos."
        )


def _generate_recommendation(result: AIAnalysisResult) -> str:
    """Gera recomendação com base no score de IA."""
    if result.ai_score < 30:
        return "Nenhuma ação necessária quanto a possível IA."

    tips = []

    if result.found_phrases_strong > 0:
        tips.append("substitua expressões formulaicas por formulações próprias")

    if result.specificity_score > 50:
        tips.append("adicione citações específicas (Autor, Ano) e dados concretos")

    if result.burstiness_score > 40:
        tips.append("varie o tamanho das frases (alterne curtas e longas)")

    if result.repetition_score > 30:
        tips.append("elimine redundâncias — cada frase deve trazer informação nova")

    if result.statistical_score > 40:
        tips.append("diversifique a estrutura — use perguntas retóricas, exemplos, contrastes")

    if not tips:
        tips = [
            "adicione referências específicas ao seu campo",
            "inclua dados concretos da sua pesquisa",
            "desenvolva argumentos com mais profundidade",
        ]

    tips_text = "; ".join(tips)

    if result.ai_score >= 70:
        return (
            f"Revise este trecho com atenção: {tips_text}. "
            f"Insira contexto próprio da sua pesquisa e verifique se o texto "
            f"reflete realmente a sua análise dos dados."
        )
    elif result.ai_score >= 50:
        return (
            f"Considere revisar: {tips_text}. "
            f"Conectar a argumentação a fontes e dados específicos "
            f"fortalece a autoria e a credibilidade."
        )
    else:
        return f"Sugestões para melhorar: {tips_text}."


def determine_combined_risk(
    plagiarism_score: float, ai_score: float
) -> tuple[str, str, str]:
    """
    Determina o risco geral combinado de plágio + IA.

    Returns:
        Tupla (risk_label, risk_color, recommendation)
    """
    plag_high = plagiarism_score >= 60
    ai_high = ai_score >= 50

    if plag_high and ai_high:
        return (
            "Alto",
            "#e74c3c",
            "Revisar fonte e autoria — possível texto de IA baseado em fonte existente",
        )
    elif plag_high and not ai_high:
        return (
            "Possível cópia",
            "#e67e22",
            "Citar ou reescrever — similaridade com fonte encontrada",
        )
    elif not plag_high and ai_high:
        return (
            "Possível IA",
            "#9b59b6",
            "Humanizar e revisar — adicionar voz autoral e exemplos",
        )
    else:
        return (
            "Baixo",
            "#2ecc71",
            "Nenhuma ação urgente",
        )
