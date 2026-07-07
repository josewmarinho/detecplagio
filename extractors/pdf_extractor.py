"""
Extração de texto de arquivos PDF usando PyMuPDF.
Preserva número de página para cada trecho extraído.
"""
from __future__ import annotations

import io
import re
from dataclasses import dataclass, field

import fitz  # PyMuPDF


@dataclass
class PageText:
    """Texto extraído de uma página específica."""
    page_number: int  # 1-indexed
    text: str


@dataclass
class PDFExtractionResult:
    """Resultado completo da extração de um PDF."""
    pages: list[PageText] = field(default_factory=list)
    full_text: str = ""
    total_pages: int = 0
    has_text: bool = True
    error: str | None = None


def extract_from_pdf(file_bytes: bytes) -> PDFExtractionResult:
    """
    Extrai texto de um arquivo PDF.

    Args:
        file_bytes: Conteúdo do arquivo PDF em bytes.

    Returns:
        PDFExtractionResult com texto por página e texto completo.
    """
    result = PDFExtractionResult()

    try:
        doc = fitz.open(stream=file_bytes, filetype="pdf")
    except Exception as e:
        result.error = f"Erro ao abrir o PDF: {e}"
        result.has_text = False
        return result

    result.total_pages = len(doc)
    all_texts: list[str] = []

    for page_num in range(len(doc)):
        page = doc[page_num]
        text = page.get_text("text")

        if text:
            # Limpar quebras de linha indevidas (hifenização)
            text = _fix_hyphenation(text)
            # Remover cabeçalhos/rodapés repetitivos (heurística simples)
            text = _remove_headers_footers(text, page_num, len(doc))

            page_text = PageText(page_number=page_num + 1, text=text.strip())
            result.pages.append(page_text)
            all_texts.append(text.strip())

    doc.close()

    result.full_text = "\n\n".join(all_texts)

    # Verificar se há texto suficiente
    total_chars = sum(len(p.text) for p in result.pages)
    if total_chars < 50:
        result.has_text = False
        result.error = (
            "Este PDF parece ser escaneado ou baseado em imagem. "
            "A versão simples do sistema ainda não possui OCR. "
            "Envie um PDF com texto selecionável ou um DOCX."
        )

    return result


def _fix_hyphenation(text: str) -> str:
    """
    Corrige palavras hifenizadas e junta linhas quebradas dentro de
    um parágrafo, MAS preserva quebras entre parágrafos.

    O PyMuPDF extrai cada linha visual do PDF como uma linha separada.
    Dentro de um parágrafo, as linhas são continuações.
    Entre parágrafos, geralmente há:
    - Uma linha vazia
    - Ou uma frase terminada com '.!?' seguida de linha com letra maiúscula
    - Ou recuo/indentação na próxima linha
    """
    # 1. Corrigir hifenização (palavras cortadas no final de linha)
    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)

    # 2. Processar linhas para detectar quebras de parágrafo
    lines = text.split("\n")
    result_lines: list[str] = []

    for i, line in enumerate(lines):
        stripped = line.strip()

        if not stripped:
            # Linha vazia = quebra de parágrafo garantida
            result_lines.append("")
            continue

        result_lines.append(stripped)

        # Decidir se o PRÓXIMO line break é parágrafo ou continuação
        if i + 1 < len(lines):
            next_line = lines[i + 1].strip()
            if not next_line:
                continue  # próxima é vazia → será tratada no loop

            # Se a linha atual termina com pontuação final E
            # a próxima começa com maiúscula → provável novo parágrafo
            if stripped and stripped[-1] in ".!?:" and next_line and next_line[0].isupper():
                result_lines.append("")  # inserir quebra de parágrafo
            # Senão é continuação → não fazer nada (as linhas serão
            # juntadas pelo fix_broken_lines do cleaner.py)

    return "\n".join(result_lines)


def _remove_headers_footers(text: str, page_num: int, total_pages: int) -> str:
    """
    Remove cabeçalhos e rodapés comuns por heurística simples.
    - Linhas muito curtas no início/fim que parecem numeração de página.
    """
    lines = text.split("\n")
    if not lines:
        return text

    cleaned = []
    for i, line in enumerate(lines):
        stripped = line.strip()
        # Pular linhas que são apenas números (numeração de página)
        if re.match(r"^\d{1,4}$", stripped):
            continue
        # Pular linhas com padrão "Página X de Y"
        if re.match(r"^[Pp]ágina\s+\d+\s+(de|/)\s+\d+$", stripped):
            continue
        # Pular linhas com padrão "X / Y" ou "X de Y" isoladas
        if re.match(r"^\d+\s*(de|/|–|-)\s*\d+$", stripped):
            continue
        cleaned.append(line)

    return "\n".join(cleaned)
