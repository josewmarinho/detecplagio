"""
Segmentação de texto em parágrafos e filtragem de parágrafos irrelevantes.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from config import MIN_PARAGRAPH_WORDS, IGNORE_PATTERNS
from text_processing.cleaner import clean_text, fix_broken_lines
from utils.helpers import word_count


@dataclass
class Paragraph:
    """Representa um parágrafo do documento."""
    index: int           # posição no documento (1-indexed)
    text: str            # texto original limpo
    page: int | None     # número da página (se disponível)
    word_count: int      # contagem de palavras
    is_relevant: bool    # se deve ser analisado


def segment_text(
    full_text: str,
    page_texts: list[tuple[int, str]] | None = None,
    min_words: int = MIN_PARAGRAPH_WORDS,
) -> list[Paragraph]:
    """
    Divide texto em parágrafos e filtra os irrelevantes.

    Args:
        full_text: Texto completo do documento.
        page_texts: Lista de tuplas (page_number, page_text) para rastrear páginas.
        min_words: Mínimo de palavras para considerar o parágrafo relevante.

    Returns:
        Lista de Paragraph com indicação de relevância.
    """
    # Limpar e corrigir
    text = clean_text(full_text)
    text = fix_broken_lines(text)

    # Se temos textos por página, mapear parágrafos a páginas
    page_map: dict[int, int] = {}  # char_offset → page_number
    if page_texts:
        offset = 0
        for page_num, page_text in page_texts:
            page_map[offset] = page_num
            offset += len(page_text) + 2  # +2 para o "\n\n" entre páginas

    # Dividir em parágrafos por linhas em branco
    raw_paragraphs = re.split(r"\n\s*\n", text)

    paragraphs: list[Paragraph] = []
    char_offset = 0

    for i, raw in enumerate(raw_paragraphs):
        raw = raw.strip()
        if not raw:
            char_offset += len(raw) + 2
            continue

        # Determinar página
        page = _find_page(char_offset, page_map)

        # Contar palavras
        wc = word_count(raw)

        # Verificar relevância
        is_relevant = _is_relevant_paragraph(raw, wc, min_words)

        paragraphs.append(
            Paragraph(
                index=len(paragraphs) + 1,
                text=raw,
                page=page,
                word_count=wc,
                is_relevant=is_relevant,
            )
        )

        char_offset += len(raw) + 2

    return paragraphs


def get_relevant_paragraphs(
    paragraphs: list[Paragraph], max_count: int
) -> list[Paragraph]:
    """Retorna apenas parágrafos relevantes, limitados a max_count."""
    relevant = [p for p in paragraphs if p.is_relevant]
    return relevant[:max_count]


def _find_page(
    char_offset: int, page_map: dict[int, int]
) -> int | None:
    """Encontra a página correspondente a um offset de caractere."""
    if not page_map:
        return None

    best_page = None
    best_offset = -1
    for offset, page in page_map.items():
        if offset <= char_offset and offset > best_offset:
            best_offset = offset
            best_page = page

    return best_page


def _is_relevant_paragraph(text: str, wc: int, min_words: int) -> bool:
    """
    Verifica se um parágrafo é relevante para análise.

    Exclui:
    - Parágrafos com menos de min_words palavras
    - Títulos (linhas curtas sem pontuação final)
    - Referências bibliográficas
    - Padrões conhecidos de seções irrelevantes
    - Parágrafos muito genéricos
    """
    # Muito curto
    if wc < min_words:
        return False

    # Verificar padrões de seções a ignorar
    text_lower = text.lower().strip()
    for pattern in IGNORE_PATTERNS:
        if re.match(pattern, text_lower, re.IGNORECASE):
            return False

    # Parece título (curto, sem pontuação final, possivelmente em caps)
    if wc < 10 and not text.rstrip().endswith((".", "!", "?", ":", ";")):
        return False

    # Referência bibliográfica (heurística: começa com autor/ano)
    if re.match(r"^[A-Z][A-Z\s,]+\.\s*\(\d{4}\)", text):
        return False
    if re.match(r"^[A-Z][a-z]+,\s+[A-Z]\.\s*\(?\d{4}\)?", text):
        return False

    # URL isolada
    if re.match(r"^https?://\S+$", text.strip()):
        return False

    # Apenas números ou caracteres especiais
    if re.match(r"^[\d\s\-–—/.,;:()]+$", text):
        return False

    return True
