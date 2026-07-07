"""
Módulo de busca web usando DuckDuckGo (ddgs).
Busca fontes potenciais para comparação de similaridade.
"""
from __future__ import annotations

import time
import logging
from dataclasses import dataclass, field

from config import SEARCH_DELAY_SECONDS

logger = logging.getLogger(__name__)


@dataclass
class SearchResult:
    """Um resultado individual de busca."""
    title: str
    url: str
    snippet: str


def search_web(
    query: str, max_results: int = 5
) -> list[SearchResult]:
    """
    Realiza busca web via DuckDuckGo.

    Args:
        query: Consulta de busca.
        max_results: Número máximo de resultados.

    Returns:
        Lista de SearchResult.
    """
    try:
        from ddgs import DDGS

        results: list[SearchResult] = []

        with DDGS() as ddgs:
            raw_results = ddgs.text(
                query,
                max_results=max_results,
                region="br-pt",
            )

            if raw_results:
                for r in raw_results:
                    results.append(
                        SearchResult(
                            title=r.get("title", ""),
                            url=r.get("href", ""),
                            snippet=r.get("body", ""),
                        )
                    )

        return results

    except ImportError:
        logger.error("Biblioteca 'ddgs' não encontrada. Instale com: pip install ddgs")
        return []
    except Exception as e:
        logger.warning(f"Erro na busca web para '{query[:50]}...': {e}")
        return []


def search_paragraph(
    queries: list[str],
    max_results_per_query: int = 5,
    delay: float = SEARCH_DELAY_SECONDS,
) -> list[SearchResult]:
    """
    Busca múltiplas consultas para um parágrafo e consolida resultados.
    Remove URLs duplicadas.

    Args:
        queries: Lista de consultas de busca.
        max_results_per_query: Resultados máximos por consulta.
        delay: Delay entre buscas (segundos).

    Returns:
        Lista consolidada de SearchResult (sem duplicatas de URL).
    """
    all_results: list[SearchResult] = []
    seen_urls: set[str] = set()

    for i, query in enumerate(queries):
        if i > 0:
            time.sleep(delay)

        results = search_web(query, max_results=max_results_per_query)

        for result in results:
            # Normalizar URL para detecção de duplicatas
            url_key = result.url.lower().rstrip("/")
            if url_key not in seen_urls:
                seen_urls.add(url_key)
                all_results.append(result)

    return all_results
