"""
Limpeza e normalização de texto extraído de documentos.
"""
from __future__ import annotations

import re
import unicodedata


def clean_text(text: str) -> str:
    """
    Limpa texto mantendo acentos e pontuação original.

    Operações:
    - Remove caracteres de controle (exceto newline e tab)
    - Corrige quebras de linha internas
    - Remove espaços duplicados
    - Remove caracteres estranhos não-textuais
    - Normaliza unicode para NFC (composição canônica)
    """
    if not text:
        return ""

    # Normalizar unicode (manter acentos compostos)
    text = unicodedata.normalize("NFC", text)

    # Remover caracteres de controle (exceto \n e \t)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]", "", text)

    # Substituir tabulações por espaço
    text = text.replace("\t", " ")

    # Remover múltiplos espaços (mantém newlines)
    text = re.sub(r"[^\S\n]+", " ", text)

    # Remover espaços antes/depois de newlines
    text = re.sub(r" *\n *", "\n", text)

    # Colapsar 3+ newlines em 2
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Remover caracteres estranhos comuns em PDFs mal formatados
    text = re.sub(r"[""''‹›«»]", '"', text)
    text = re.sub(r"[–—]", "-", text)
    text = re.sub(r"…", "...", text)
    text = re.sub(r"\u00a0", " ", text)  # non-breaking space

    # Limpar espaços finais
    text = text.strip()

    return text


def fix_broken_lines(text: str) -> str:
    """
    Junta linhas que foram quebradas incorretamente no meio de frases.
    Preserva quebras de parágrafo (linhas vazias).
    """
    lines = text.split("\n")
    result: list[str] = []
    buffer = ""

    for line in lines:
        stripped = line.strip()

        if not stripped:
            # Linha vazia = quebra de parágrafo
            if buffer:
                result.append(buffer.strip())
                buffer = ""
            result.append("")
            continue

        if buffer:
            # Se a linha anterior não terminou com pontuação final,
            # é provável que seja continuação
            last_char = buffer.rstrip()[-1] if buffer.rstrip() else ""
            if last_char in ".!?:;":
                result.append(buffer.strip())
                buffer = stripped
            else:
                buffer += " " + stripped
        else:
            buffer = stripped

    if buffer:
        result.append(buffer.strip())

    return "\n".join(result)


def remove_extra_whitespace(text: str) -> str:
    """Remove espaços duplicados preservando estrutura."""
    text = re.sub(r" {2,}", " ", text)
    lines = [line.strip() for line in text.split("\n")]
    return "\n".join(lines)
