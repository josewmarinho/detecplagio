"""
Gerador de relatório HTML a partir dos resultados da análise.
Suporta dados de plágio e detecção de IA.
"""
from __future__ import annotations

from pathlib import Path

from comparison.scorer import ParagraphAnalysis
from ai_detection.ai_scorer import AIAnalysisResult
from utils.helpers import (
    format_percentage,
    now_str,
    domain_from_url,
    safe_url,
    risk_color,
)
from config import RISK_COLORS, AI_RISK_COLORS


# Caminho do template
TEMPLATE_PATH = Path(__file__).parent / "template.html"


def generate_html_report(
    filename: str,
    all_paragraphs: list[ParagraphAnalysis],
    analyzed_paragraphs: list[ParagraphAnalysis],
    ai_results: dict[int, AIAnalysisResult] | None = None,
) -> str:
    """
    Gera um relatório HTML completo.

    Args:
        filename: Nome do arquivo analisado.
        all_paragraphs: Todos os parágrafos (para contagem total).
        analyzed_paragraphs: Apenas os parágrafos analisados (com resultados).
        ai_results: Dict paragraph_index → AIAnalysisResult (opcional).
    """
    template = TEMPLATE_PATH.read_text(encoding="utf-8")

    # Calcular métricas
    total = len(all_paragraphs)
    analyzed = len(analyzed_paragraphs)
    flagged = sum(
        1 for p in analyzed_paragraphs
        if p.best_result and p.best_result.risk_key in ("attention", "possible", "high")
    )

    # Score geral plágio
    scores = [
        p.best_result.final_score
        for p in analyzed_paragraphs
        if p.best_result
    ]
    overall_score = sum(scores) / len(scores) if scores else 0.0
    overall_color = _get_overall_color(overall_score)

    # Risk bar
    risk_counts = {"low": 0, "attention": 0, "possible": 0, "high": 0}
    for p in analyzed_paragraphs:
        if p.best_result:
            risk_counts[p.best_result.risk_key] = risk_counts.get(p.best_result.risk_key, 0) + 1

    risk_bar_segments = _generate_risk_bar(risk_counts, analyzed)

    # Table rows (com IA se disponível)
    table_rows = _generate_table_rows(analyzed_paragraphs, ai_results)

    # Detail cards
    detail_cards = _generate_detail_cards(analyzed_paragraphs, ai_results)

    # AI summary card
    ai_summary_card = ""
    if ai_results:
        ai_scores = [r.ai_score for r in ai_results.values()]
        avg_ai = sum(ai_scores) / len(ai_scores) if ai_scores else 0
        ai_color = _get_ai_color(avg_ai)
        ai_summary_card = f"""
        <div class="summary-card">
            <div class="value" style="color: {ai_color}">{format_percentage(avg_ai)}</div>
            <div class="label">Indícios de IA (média)</div>
        </div>
        """

    # Substituir placeholders
    html = template.replace("{{filename}}", filename)
    html = html.replace("{{date}}", now_str())
    html = html.replace("{{total_paragraphs}}", str(total))
    html = html.replace("{{analyzed_paragraphs}}", str(analyzed))
    html = html.replace("{{flagged_paragraphs}}", str(flagged))
    html = html.replace("{{overall_score}}", format_percentage(overall_score))
    html = html.replace("{{overall_color}}", overall_color)
    html = html.replace("{{risk_bar_segments}}", risk_bar_segments)
    html = html.replace("{{table_rows}}", table_rows)
    html = html.replace("{{detail_cards}}", detail_cards)
    html = html.replace("{{ai_summary_card}}", ai_summary_card)

    return html


def _get_overall_color(score: float) -> str:
    if score >= 80:
        return RISK_COLORS["high"]
    elif score >= 60:
        return RISK_COLORS["possible"]
    elif score >= 40:
        return RISK_COLORS["attention"]
    return RISK_COLORS["low"]


def _get_ai_color(score: float) -> str:
    if score >= 70:
        return AI_RISK_COLORS["ai_high"]
    elif score >= 50:
        return AI_RISK_COLORS["ai_moderate"]
    elif score >= 30:
        return AI_RISK_COLORS["ai_mild"]
    return AI_RISK_COLORS["ai_low"]


def _generate_risk_bar(risk_counts: dict, total: int) -> str:
    if total == 0:
        return ""

    segments = []
    labels = {
        "low": ("Baixo", RISK_COLORS["low"]),
        "attention": ("Atenção", RISK_COLORS["attention"]),
        "possible": ("Possível", RISK_COLORS["possible"]),
        "high": ("Forte", RISK_COLORS["high"]),
    }

    for key in ["low", "attention", "possible", "high"]:
        count = risk_counts.get(key, 0)
        if count > 0:
            pct = (count / total) * 100
            label, color = labels[key]
            segments.append(
                f'<div style="width:{pct:.1f}%;background:{color}">'
                f'{count} {label}</div>'
            )

    return "\n".join(segments)


def _generate_table_rows(
    paragraphs: list[ParagraphAnalysis],
    ai_results: dict[int, AIAnalysisResult] | None = None,
) -> str:
    rows = []
    for p in paragraphs:
        if not p.best_result:
            continue

        r = p.best_result
        page_str = str(p.page) if p.page else "-"
        score_str = format_percentage(r.final_score)
        risk_class = f"risk-{r.risk_key}"
        source = (
            f'<a href="{safe_url(r.url)}" target="_blank">'
            f'{domain_from_url(r.url)}</a>'
            if r.url and r.final_score >= 30
            else "Nenhuma fonte relevante"
        )

        # Coluna de IA
        ai_cell = "-"
        if ai_results and p.paragraph_index in ai_results:
            ai = ai_results[p.paragraph_index]
            ai_cell = f'<span style="color:{ai.risk_color}">{format_percentage(ai.ai_score)}</span>'

        rows.append(f"""
            <tr>
                <td>{p.paragraph_index}</td>
                <td>{page_str}</td>
                <td>{score_str}</td>
                <td>{ai_cell}</td>
                <td><span class="risk-badge {risk_class}">{r.risk_icon} {r.risk_label}</span></td>
                <td>{source}</td>
            </tr>
        """)

    return "\n".join(rows)


def _generate_detail_cards(
    paragraphs: list[ParagraphAnalysis],
    ai_results: dict[int, AIAnalysisResult] | None = None,
) -> str:
    cards = []
    for p in paragraphs:
        if not p.best_result:
            continue
        r = p.best_result

        # Mostrar card se plágio >= atenção OU IA >= indícios leves
        ai = ai_results.get(p.paragraph_index) if ai_results else None
        show_plagiarism = r.risk_key != "low"
        show_ai = ai is not None and ai.ai_score >= 30

        if not show_plagiarism and not show_ai:
            continue

        color = risk_color(r.risk_key) if show_plagiarism else (ai.risk_color if ai else "#2ecc71")
        css_class = r.risk_key if show_plagiarism else "attention"

        page_str = f" — Página {p.page}" if p.page else ""
        header = f"{r.risk_icon} Parágrafo {p.paragraph_index}{page_str}"

        card = f"""
        <div class="detail-card {css_class}">
            <h3>{header}</h3>

            <div class="detail-section">
                <div class="label">Texto analisado</div>
                <div class="text">{_escape_html(p.paragraph_text[:600])}</div>
            </div>
        """

        # Seção de plágio
        if show_plagiarism:
            card += f"""
            <div class="detail-section">
                <div class="label">Plágio estimado: {format_percentage(r.final_score)}</div>
                <div class="text">{r.similarity_type}</div>
            </div>
            """
            if r.best_match_text:
                card += f"""
                <div class="detail-section">
                    <div class="label">Trecho encontrado na fonte</div>
                    <div class="text">{_escape_html(r.best_match_text)}</div>
                </div>
                """
            if r.url:
                card += f"""
                <div class="detail-section">
                    <div class="label">Fonte</div>
                    <div class="text">
                        <a href="{safe_url(r.url)}" target="_blank">{r.title or r.url}</a>
                    </div>
                </div>
                """

        # Seção de IA
        if show_ai and ai:
            card += f"""
            <div class="detail-section">
                <div class="label">{ai.risk_icon} Indícios de IA: {format_percentage(ai.ai_score)} — {ai.risk_label}</div>
                <div class="text">{_escape_html(ai.explanation)}</div>
            </div>
            """
            if ai.signals:
                signals_html = "<br>".join(f"• {_escape_html(s)}" for s in ai.signals[:5])
                card += f"""
                <div class="detail-section">
                    <div class="label">Sinais detectados</div>
                    <div class="text">{signals_html}</div>
                </div>
                """
            if ai.recommendation:
                card += f"""
                <div class="detail-section">
                    <div class="label">Recomendação</div>
                    <div class="text">{_escape_html(ai.recommendation)}</div>
                </div>
                """

        # Scores
        card += f"""
            <div class="scores">
                <span class="score-pill">Plágio: {format_percentage(r.final_score)}</span>
        """
        if ai:
            card += f'<span class="score-pill">IA: {format_percentage(ai.ai_score)}</span>'
        card += """
            </div>
        </div>
        """

        cards.append(card)

    return "\n".join(cards)


def _escape_html(text: str) -> str:
    """Escapa caracteres HTML básicos."""
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&#39;")
    )
