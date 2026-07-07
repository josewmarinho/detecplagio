"""
Extração de texto de arquivos DOCX usando python-docx.
"""
from __future__ import annotations

import io
import re
from dataclasses import dataclass, field

from docx import Document
from docx.enum.text import WD_PARAGRAPH_ALIGNMENT


@dataclass
class DocxExtractionResult:
    """Resultado completo da extração de um DOCX."""
    paragraphs: list[str] = field(default_factory=list)
    full_text: str = ""
    has_text: bool = True
    error: str | None = None


def extract_from_docx(file_bytes: bytes) -> DocxExtractionResult:
    """
    Extrai texto de um arquivo DOCX.

    Args:
        file_bytes: Conteúdo do arquivo DOCX em bytes.

    Returns:
        DocxExtractionResult com parágrafos e texto completo.
    """
    result = DocxExtractionResult()

    try:
        doc = Document(io.BytesIO(file_bytes))
    except Exception as e:
        result.error = f"Erro ao abrir o DOCX: {e}"
        result.has_text = False
        return result

    paragraphs: list[str] = []

    for para in doc.paragraphs:
        text = para.text.strip()

        if not text:
            continue

        # Remover espaços duplicados
        text = re.sub(r" {2,}", " ", text)
        # Remover tabulações
        text = text.replace("\t", " ")
        # Limpar espaços ao redor
        text = text.strip()

        if text:
            paragraphs.append(text)

    result.paragraphs = paragraphs
    result.full_text = "\n\n".join(paragraphs)

    if not paragraphs or len(result.full_text) < 50:
        result.has_text = False
        result.error = (
            "O arquivo DOCX não contém texto suficiente para análise. "
            "Verifique se o documento possui conteúdo textual."
        )

    return result
