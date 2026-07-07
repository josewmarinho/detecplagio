"""
Módulo para download e extração de texto de páginas web.
Usa trafilatura para extração limpa de conteúdo principal.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import httpx
import trafilatura

logger = logging.getLogger(__name__)

# User-Agent para requisições
USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/120.0.0.0 Safari/537.36"
)


@dataclass
class FetchedSource:
    """Fonte baixada e processada."""
    url: str
    title: str
    text: str
    success: bool
    error: str | None = None


def fetch_source(url: str, timeout: int = 10) -> FetchedSource:
    """
    Baixa e extrai texto de uma página web.

    Args:
        url: URL da página.
        timeout: Timeout em segundos.

    Returns:
        FetchedSource com texto extraído ou erro.
    """
    try:
        # Baixar HTML
        response = httpx.get(
            url,
            timeout=timeout,
            follow_redirects=True,
            headers={"User-Agent": USER_AGENT},
        )
        response.raise_for_status()

        html = response.text

        if not html or len(html) < 100:
            return FetchedSource(
                url=url, title="", text="", success=False,
                error="Página sem conteúdo"
            )

        # Extrair texto com trafilatura
        text = trafilatura.extract(
            html,
            include_comments=False,
            include_tables=False,
            no_fallback=False,
            favor_precision=True,
        )

        if not text or len(text) < 50:
            return FetchedSource(
                url=url, title="", text="", success=False,
                error="Texto insuficiente extraído da página"
            )

        # Extrair título
        metadata = trafilatura.extract(
            html,
            output_format="json",
            include_comments=False,
        )
        title = ""
        if metadata:
            import json
            try:
                meta_dict = json.loads(metadata)
                title = meta_dict.get("title", "")
            except (json.JSONDecodeError, TypeError):
                pass

        if not title:
            # Tentar extrair do HTML diretamente
            import re
            title_match = re.search(r"<title[^>]*>(.*?)</title>", html, re.IGNORECASE | re.DOTALL)
            if title_match:
                title = title_match.group(1).strip()

        return FetchedSource(
            url=url,
            title=title[:200] if title else url,
            text=text,
            success=True,
        )

    except httpx.TimeoutException:
        return FetchedSource(
            url=url, title="", text="", success=False,
            error="Timeout ao acessar a página"
        )
    except httpx.HTTPStatusError as e:
        return FetchedSource(
            url=url, title="", text="", success=False,
            error=f"Erro HTTP {e.response.status_code}"
        )
    except Exception as e:
        logger.warning(f"Erro ao buscar '{url}': {e}")
        return FetchedSource(
            url=url, title="", text="", success=False,
            error=str(e)[:200]
        )


def fetch_multiple_sources(
    urls: list[tuple[str, str]],  # (url, title)
    timeout: int = 10,
) -> list[FetchedSource]:
    """
    Baixa múltiplas fontes sequencialmente.

    Args:
        urls: Lista de tuplas (url, título_da_busca).
        timeout: Timeout por página.

    Returns:
        Lista de FetchedSource.
    """
    sources: list[FetchedSource] = []

    for url, search_title in urls:
        source = fetch_source(url, timeout=timeout)
        if source.success and not source.title:
            source.title = search_title
        sources.append(source)

    return sources
