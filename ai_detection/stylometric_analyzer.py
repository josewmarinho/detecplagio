"""
Análise estilométrica para detecção de IA.
Detecta padrões de estilo, conectores excessivos e expressões genéricas.
Suporta modo acadêmico com limiares calibrados para texto formal.
"""
from __future__ import annotations

import re
from config import (
    AI_GENERIC_PHRASES_STRONG,
    AI_GENERIC_PHRASES_MILD,
    AI_GENERIC_PHRASES,
    AI_CONNECTORS,
    STOPWORDS_PT,
    AI_ACADEMIC_CONNECTOR_DENSITY_THRESHOLD,
    AI_ACADEMIC_MIN_PHRASES_FOR_FLAG,
)


def analyze_stylometric(text: str, academic_mode: bool = False) -> dict:
    """
    Analisa estilo do texto buscando padrões típicos de IA.

    Args:
        text: Texto do parágrafo.
        academic_mode: Se True, ajusta limiares para texto acadêmico formal.

    Returns:
        Dict com:
        - score: 0-100
        - signals: sinais detectados
        - found_phrases: expressões genéricas encontradas
        - metrics: dict com valores
    """
    text_lower = text.lower()
    words = re.findall(r"\b[a-zA-ZÀ-ÿ]+\b", text_lower)
    sentences = _split_sentences(text)

    if len(words) < 20:
        return {
            "score": 0.0,
            "signals": [],
            "found_phrases": [],
            "metrics": {},
            "limited": True,
        }

    score = 0.0
    signals = []

    # ── 1. Expressões genéricas típicas de IA ──
    # No modo acadêmico, as frases MILD valem menos
    found_strong = []
    found_mild = []

    for phrase in AI_GENERIC_PHRASES_STRONG:
        if phrase in text_lower:
            found_strong.append(phrase)

    for phrase in AI_GENERIC_PHRASES_MILD:
        if phrase in text_lower:
            found_mild.append(phrase)

    found_phrases = found_strong + found_mild

    if academic_mode:
        # No modo acadêmico: STRONG valem 7 pts, MILD valem apenas 2 pts
        # E precisa de mais frases para flagrar
        min_for_flag = AI_ACADEMIC_MIN_PHRASES_FOR_FLAG
        strong_score = len(found_strong) * 7
        mild_score = len(found_mild) * 2
        phrase_total = strong_score + mild_score

        if len(found_strong) >= 3:
            score += min(30, phrase_total)
            signals.append(
                f"{len(found_strong)} expressões fortemente associadas a IA encontradas"
            )
        elif len(found_phrases) >= min_for_flag:
            score += min(20, phrase_total)
            signals.append(
                f"{len(found_phrases)} expressões encontradas "
                f"({len(found_strong)} fortes, {len(found_mild)} comuns em textos acadêmicos)"
            )
    else:
        # Modo normal
        phrase_density = len(found_phrases) / max(1, len(sentences))
        if len(found_phrases) >= 3:
            phrase_score = min(35, len(found_phrases) * 7)
            score += phrase_score
            signals.append(
                f"{len(found_phrases)} expressões genéricas típicas de IA encontradas"
            )
        elif len(found_phrases) >= 1:
            score += len(found_phrases) * 4
            if len(found_phrases) >= 2:
                signals.append(
                    f"{len(found_phrases)} expressões comuns em textos de IA detectadas"
                )

    # ── 2. Densidade de conectores argumentativos ──
    connector_count = 0
    for connector in AI_CONNECTORS:
        connector_count += len(re.findall(
            r"\b" + re.escape(connector) + r"\b", text_lower
        ))

    connector_density = connector_count / max(1, len(sentences))

    if academic_mode:
        # No modo acadêmico, conectores são esperados — limiar mais alto
        threshold = AI_ACADEMIC_CONNECTOR_DENSITY_THRESHOLD
        if connector_density > threshold + 0.5:
            conn_score = min(15, (connector_density - threshold) * 10)
            score += conn_score
            signals.append(
                f"Densidade de conectores acima do esperado mesmo para texto acadêmico "
                f"({connector_count} em {len(sentences)} frases)"
            )
    else:
        if connector_density > 1.5:
            conn_score = min(25, (connector_density - 1.5) * 15)
            score += conn_score
            signals.append(
                f"Alta densidade de conectores argumentativos "
                f"({connector_count} em {len(sentences)} frases)"
            )
        elif connector_density > 1.0:
            score += 8
            signals.append("Uso frequente de conectores argumentativos")

    # ── 3. Tom impessoal ──
    personal_markers = _count_personal_markers(text_lower)
    impersonal_ratio = 1 - (personal_markers / max(1, len(sentences)))

    if academic_mode:
        # Tom impessoal é NORMAL em textos acadêmicos — não penalizar
        pass
    else:
        if impersonal_ratio > 0.9 and len(sentences) >= 3:
            score += 12
            signals.append("Tom predominantemente impessoal")

    # ── 4. Ausência de exemplos concretos ──
    concrete_markers = _count_concrete_markers(text_lower)
    if concrete_markers == 0 and len(sentences) >= 4:
        if academic_mode:
            score += 5  # menos peso — nem todo parágrafo acadêmico tem exemplos
        else:
            score += 8
            signals.append("Ausência de exemplos concretos ou dados específicos")

    # ── 5. Excesso de equilíbrio estrutural ──
    if sentences and len(sentences) >= 3:
        starts = [s.split()[0].lower() if s.split() else "" for s in sentences]
        unique_starts = len(set(starts))
        if unique_starts / len(starts) < 0.5:
            score += 10
            signals.append("Estrutura repetitiva no início das frases")

    score = min(100.0, max(0.0, score))

    metrics = {
        "generic_phrases_strong": len(found_strong),
        "generic_phrases_mild": len(found_mild),
        "generic_phrases_total": len(found_phrases),
        "connector_count": connector_count,
        "connector_density": round(connector_density, 2),
        "impersonal_ratio": round(impersonal_ratio, 2),
        "concrete_markers": concrete_markers,
        "personal_markers": personal_markers,
        "academic_mode": academic_mode,
    }

    return {
        "score": score,
        "signals": signals,
        "found_phrases": found_phrases,
        "metrics": metrics,
        "limited": False,
    }


def _split_sentences(text: str) -> list[str]:
    """Divide texto em frases."""
    sentences = re.split(r"[.!?]+", text)
    return [s.strip() for s in sentences if s.strip() and len(s.split()) >= 3]


def _count_personal_markers(text: str) -> int:
    """Conta marcadores de voz pessoal."""
    markers = [
        r"\beu\b", r"\bminha?\b", r"\bmeus?\b", r"\bnosso[sa]?\b",
        r"\bnós\b", r"\bacredito\b", r"\bpenso\b", r"\bdefendo\b",
        r"\bna minha opinião\b", r"\bna minha experiência\b",
        r"\bao meu ver\b", r"\bdo meu ponto de vista\b",
        r"\bpessoalmente\b", r"\bconfesso\b", r"\breconheço\b",
    ]
    count = 0
    for pattern in markers:
        count += len(re.findall(pattern, text))
    return count


def _count_concrete_markers(text: str) -> int:
    """Conta indicadores de exemplos concretos, dados, citações."""
    markers = [
        r"\bpor exemplo\b", r"\bcomo exemplo\b", r"\bum exemplo\b",
        r"\bsegundo\s+[A-Z]", r"\bde acordo com\b", r"\bconforme\b",
        r"\b\d{4}\b",  # anos
        r"\b\d+[.,]\d+%?\b",  # números com decimais
        r"\bcerca de\s+\d",  # quantidades
        r"\bapenas\s+\d",
        r"\bpesquisa\s+(do|da|de)\b",
        r"\bestudo\s+(do|da|de)\b",
        r"\bdados\s+(do|da|de)\b",
    ]
    count = 0
    for pattern in markers:
        count += len(re.findall(pattern, text, re.IGNORECASE))
    return count
