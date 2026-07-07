"""
Análise de especificidade para detecção de IA em contexto acadêmico.
Detecta presença de citações, dados concretos, referências e vocabulário técnico.

Textos humanos acadêmicos geralmente contêm:
- Citações no formato (Autor, Ano)
- Dados numéricos específicos (p < 0.05, n = 150)
- Referências a tabelas, figuras, gráficos
- Nomes próprios de autores, instituições, locais
- Vocabulário técnico específico do domínio

Textos de IA geralmente são:
- Genéricos, sem dados concretos
- Sem citações reais (ou com citações inventadas)
- Com afirmações vagas ("diversos autores apontam...")
- Com conclusões que não se conectam a evidências específicas

Quanto MAIS específico o texto, MENOR a suspeita de IA.
"""
from __future__ import annotations

import re

from config import SPECIFICITY_CITATION_PATTERNS, SPECIFICITY_DATA_PATTERNS


def analyze_specificity(text: str) -> dict:
    """
    Analisa a especificidade do texto — presença de citações,
    dados concretos, nomes e evidências.

    Returns:
        Dict com:
        - score: 0-100 (maior = MAIS indícios de IA, ou seja, texto GENÉRICO)
        - signals: sinais detectados
        - metrics: valores individuais
        - specificity: valor bruto (0-1, maior = mais específico = menos IA)
    """
    text_lower = text.lower()
    sentences = _split_sentences(text)

    if len(sentences) < 2:
        return {
            "score": 0.0,
            "signals": [],
            "metrics": {},
            "specificity": 0.5,
            "limited": True,
        }

    signals = []
    num_sentences = len(sentences)

    # ── 1. Citações acadêmicas ──
    citation_count = 0
    for pattern in SPECIFICITY_CITATION_PATTERNS:
        citation_count += len(re.findall(pattern, text))

    citations_per_sentence = citation_count / num_sentences

    # ── 2. Dados concretos (números, estatísticas) ──
    data_count = 0
    for pattern in SPECIFICITY_DATA_PATTERNS:
        data_count += len(re.findall(pattern, text, re.IGNORECASE))

    data_per_sentence = data_count / num_sentences

    # ── 3. Nomes próprios (pessoas, instituições, locais) ──
    # Padrão simples: palavras com maiúscula que não estão no início de frase
    proper_nouns = _count_proper_nouns(text)
    proper_per_sentence = proper_nouns / num_sentences

    # ── 4. Expressões vagas (sinal de IA) ──
    vague_patterns = [
        r"\bdiversos\s+(?:autores|estudos|pesquisas|trabalhos)\b",
        r"\bmuitos\s+(?:autores|estudos|pesquisas|especialistas)\b",
        r"\bvários\s+(?:autores|estudos|pesquisas)\b",
        r"\bestudos\s+(?:mostram|indicam|apontam|demonstram|revelam)\b",
        r"\bpesquisas\s+(?:mostram|indicam|apontam|demonstram|revelam)\b",
        r"\ba\s+literatura\s+(?:mostra|indica|aponta|demonstra|sugere)\b",
        r"\bautores\s+(?:como|tais como)\b",
        r"\bsegundo\s+(?:a literatura|diversos|alguns|vários)\b",
        r"\bde acordo com\s+(?:a literatura|diversos|alguns|vários)\b",
    ]
    vague_count = 0
    for pattern in vague_patterns:
        vague_count += len(re.findall(pattern, text_lower))

    vague_per_sentence = vague_count / num_sentences

    # ── 5. Exemplos concretos ──
    example_markers = [
        r"\bpor exemplo\b", r"\bcomo exemplo\b", r"\bum exemplo\b",
        r"\ba título de exemplo\b", r"\bexemplificando\b",
        r"\bcaso\s+(?:do|da|de)\b",
    ]
    example_count = 0
    for pattern in example_markers:
        example_count += len(re.findall(pattern, text_lower))

    # ── Calcular especificidade composta ──
    specificity = 0.0

    # Citações contribuem fortemente
    if citations_per_sentence > 0.5:
        specificity += 0.35
    elif citations_per_sentence > 0.2:
        specificity += 0.25
    elif citation_count > 0:
        specificity += 0.15

    # Dados concretos
    if data_per_sentence > 0.3:
        specificity += 0.25
    elif data_count > 0:
        specificity += 0.15

    # Nomes próprios
    if proper_per_sentence > 0.5:
        specificity += 0.15
    elif proper_nouns > 0:
        specificity += 0.08

    # Exemplos
    if example_count > 0:
        specificity += 0.10

    # Expressões vagas reduzem especificidade
    if vague_count > 0:
        specificity -= vague_count * 0.08

    specificity = max(0.0, min(1.0, specificity))

    # ── Converter especificidade em score de IA ──
    # Alta especificidade = baixo score de IA
    # Baixa especificidade = alto score de IA
    score = (1.0 - specificity) * 100

    # Ajustes finais
    if citation_count == 0 and data_count == 0 and example_count == 0:
        # Texto completamente genérico
        score = min(100, score + 20)
        signals.append(
            "Nenhuma citação, dado concreto ou exemplo específico encontrado"
        )
    elif citation_count == 0:
        signals.append("Nenhuma citação acadêmica encontrada (Autor, Ano)")

    if vague_count >= 2:
        score = min(100, score + 10)
        signals.append(
            f"{vague_count} referências vagas a 'diversos autores/estudos' sem especificar"
        )

    if citation_count >= 2:
        signals.append(
            f"{citation_count} citações acadêmicas encontradas — "
            f"reduz indícios de IA"
        )
    if data_count >= 2:
        signals.append(
            f"{data_count} dados concretos/estatísticos encontrados"
        )

    score = max(0.0, min(100.0, score))

    metrics = {
        "citation_count": citation_count,
        "citations_per_sentence": round(citations_per_sentence, 2),
        "data_count": data_count,
        "data_per_sentence": round(data_per_sentence, 2),
        "proper_nouns": proper_nouns,
        "vague_references": vague_count,
        "example_count": example_count,
        "specificity": round(specificity, 3),
    }

    return {
        "score": score,
        "signals": signals,
        "metrics": metrics,
        "specificity": specificity,
        "limited": False,
    }


def _split_sentences(text: str) -> list[str]:
    """Divide texto em frases."""
    sentences = re.split(r"[.!?]+", text)
    return [s.strip() for s in sentences if s.strip() and len(s.split()) >= 3]


def _count_proper_nouns(text: str) -> int:
    """
    Conta possíveis nomes próprios que não estão no início de frase.
    """
    sentences = re.split(r"[.!?]+", text)
    count = 0
    for s in sentences:
        s = s.strip()
        if not s:
            continue
        words = s.split()
        # Ignorar primeira palavra (início de frase)
        for word in words[1:]:
            # Palavra capitalizada que não é artigo/preposição
            clean = re.sub(r"[^a-zA-ZÀ-ÿ]", "", word)
            if clean and clean[0].isupper() and len(clean) > 2:
                count += 1
    return count
