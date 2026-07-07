"""
Gerador de consultas de busca a partir de parágrafos.
Cria consultas otimizadas para encontrar fontes online.
"""
from __future__ import annotations

import re
from config import STOPWORDS_PT


def build_queries(text: str, max_queries: int = 2) -> list[str]:
    """
    Gera consultas de busca a partir de um parágrafo.

    Estratégia:
    1. Extrai a frase mais distintiva e envolve em aspas (busca exata)
    2. Seleciona termos-chave mais relevantes (busca por termos)

    Args:
        text: Texto do parágrafo.
        max_queries: Número máximo de consultas a gerar.

    Returns:
        Lista de strings de consulta.
    """
    queries: list[str] = []

    # === Consulta 1: Frase exata ===
    exact_phrase = _extract_distinctive_phrase(text)
    if exact_phrase:
        queries.append(f'"{exact_phrase}"')

    if len(queries) >= max_queries:
        return queries

    # === Consulta 2: Termos-chave ===
    key_terms = _extract_key_terms(text, n_terms=7)
    if key_terms:
        terms_query = " ".join(key_terms)
        # Evitar duplicar se for muito parecido com a consulta exata
        if not queries or terms_query.lower() != exact_phrase.lower():
            queries.append(terms_query)

    return queries[:max_queries]


def _extract_distinctive_phrase(text: str, min_words: int = 8, max_words: int = 14) -> str:
    """
    Extrai a frase mais distintiva do parágrafo.
    Prioriza frases com termos técnicos, nomes próprios ou palavras longas.
    """
    # Dividir em sentenças
    sentences = re.split(r"[.!?]+", text)
    sentences = [s.strip() for s in sentences if s.strip()]

    if not sentences:
        # Fallback: pegar trecho do meio do parágrafo
        words = text.split()
        if len(words) >= min_words:
            start = max(0, len(words) // 4)
            end = min(len(words), start + max_words)
            return " ".join(words[start:end])
        return text[:200]

    # Pontuar cada sentença por "distintividade"
    best_sentence = ""
    best_score = -1

    for sentence in sentences:
        words = sentence.split()
        if len(words) < min_words // 2:
            continue

        score = _score_distinctiveness(sentence)
        if score > best_score:
            best_score = score
            best_sentence = sentence

    if not best_sentence:
        best_sentence = sentences[0]

    # Truncar se muito longa
    words = best_sentence.split()
    if len(words) > max_words:
        # Pegar o trecho mais distintivo dentro da sentença
        best_window = words[:max_words]
        best_window_score = 0
        for i in range(len(words) - min_words + 1):
            window = words[i : i + max_words]
            w_score = _score_distinctiveness(" ".join(window))
            if w_score > best_window_score:
                best_window_score = w_score
                best_window = window

        return " ".join(best_window)

    return best_sentence


def _extract_key_terms(text: str, n_terms: int = 7) -> list[str]:
    """
    Extrai os termos mais relevantes do texto.
    Filtra stopwords e prioriza palavras longas e pouco comuns.
    """
    words = re.findall(r"\b[a-zA-ZÀ-ÿ]+\b", text)

    # Filtrar stopwords e palavras muito curtas
    candidates = [
        w for w in words
        if w.lower() not in STOPWORDS_PT and len(w) > 3
    ]

    if not candidates:
        return []

    # Pontuar cada palavra por tamanho e presença de maiúsculas
    word_scores: dict[str, float] = {}
    for word in candidates:
        key = word.lower()
        score = len(word)  # palavras longas são mais distintivas
        if word[0].isupper() and not word.isupper():
            score += 3  # possível nome próprio
        if len(word) > 8:
            score += 2  # termos técnicos tendem a ser longos
        word_scores[key] = max(word_scores.get(key, 0), score)

    # Ordenar por score e pegar os melhores
    sorted_terms = sorted(word_scores.items(), key=lambda x: x[1], reverse=True)

    # Retornar na forma original (primeira ocorrência)
    selected: list[str] = []
    seen: set[str] = set()
    for term_lower, _ in sorted_terms:
        if term_lower not in seen and len(selected) < n_terms:
            # Encontrar a forma original no texto
            for word in candidates:
                if word.lower() == term_lower:
                    selected.append(word)
                    seen.add(term_lower)
                    break

    return selected


def _score_distinctiveness(text: str) -> float:
    """
    Calcula um score de "quão distintivo" é um trecho de texto.
    Maior score = mais provável de ser encontrável em busca.
    """
    words = text.split()
    score = 0.0

    for word in words:
        clean = re.sub(r"[^\w]", "", word)
        if not clean:
            continue

        # Ignorar stopwords
        if clean.lower() in STOPWORDS_PT:
            continue

        # Palavras longas são mais distintivas
        score += min(len(clean), 12) * 0.5

        # Nomes próprios (capitalização)
        if clean[0].isupper() and not clean.isupper():
            score += 2

        # Termos técnicos (palavras muito longas)
        if len(clean) > 10:
            score += 3

    return score
