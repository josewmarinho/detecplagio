"""
Funções auxiliares usadas em todo o sistema.
"""
from __future__ import annotations

import re
import unicodedata
from datetime import datetime

from config import (
    RISK_THRESHOLDS, RISK_LABELS, RISK_COLORS, RISK_ICONS,
    AI_RISK_THRESHOLDS, AI_RISK_LABELS, AI_RISK_COLORS, AI_RISK_ICONS,
)


def classify_risk(score: float) -> str:
    """Retorna a chave de risco com base no score (0–100).

    Usa apenas o limite inferior de cada faixa, avaliando da mais alta
    para a mais baixa. Assim scores fracionários (ex.: 44,5) nunca caem
    em um vão entre faixas.
    """
    score = max(0.0, min(100.0, score))
    for key in ("high", "possible", "attention", "low"):
        low, _ = RISK_THRESHOLDS[key]
        if score >= low:
            return key
    return "low"


def risk_label(key: str) -> str:
    return RISK_LABELS.get(key, "Desconhecido")


def risk_color(key: str) -> str:
    return RISK_COLORS.get(key, "#95a5a6")


def risk_icon(key: str) -> str:
    return RISK_ICONS.get(key, "❓")


def normalize_text(text: str) -> str:
    """
    Normaliza texto para comparação:
    - minúsculas
    - remove acentos
    - remove pontuação
    - colapsa espaços
    """
    text = text.lower()
    # Remove acentos
    text = unicodedata.normalize("NFD", text)
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    # Remove pontuação, mantém espaços e alfanuméricos
    text = re.sub(r"[^\w\s]", " ", text)
    # Colapsa espaços
    text = re.sub(r"\s+", " ", text).strip()
    return text


def truncate_text(text: str, max_chars: int = 300) -> str:
    """Trunca texto adicionando reticências se necessário."""
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rsplit(" ", 1)[0] + "..."


def word_count(text: str) -> int:
    """Conta palavras em um texto."""
    return len(text.split())


def format_percentage(value: float) -> str:
    """Formata valor float como percentual."""
    return f"{value:.0f}%"


def now_str() -> str:
    """Retorna data/hora atual formatada."""
    return datetime.now().strftime("%d/%m/%Y às %H:%M")


def create_text_windows(
    text: str, window_size: int = 150, overlap: int = 50
) -> list[str]:
    """
    Divide texto em janelas deslizantes de `window_size` palavras
    com sobreposição de `overlap` palavras.
    """
    words = text.split()
    if len(words) <= window_size:
        return [text]

    windows = []
    step = max(1, window_size - overlap)
    for i in range(0, len(words), step):
        window = " ".join(words[i : i + window_size])
        windows.append(window)
        if i + window_size >= len(words):
            break
    return windows


def safe_url(url: str) -> str:
    """Retorna URL segura para exibição."""
    if not url:
        return "#"
    if not url.startswith(("http://", "https://")):
        return f"https://{url}"
    return url


def domain_from_url(url: str) -> str:
    """Extrai domínio de uma URL."""
    try:
        from urllib.parse import urlparse
        parsed = urlparse(url)
        return parsed.netloc or url
    except Exception:
        return url
