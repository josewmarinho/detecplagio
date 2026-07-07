"""
Gerador de relatório em texto plano otimizado para colar em LLMs.
Produz um resumo estruturado de cada parágrafo com sugestões de melhoria.
"""
from __future__ import annotations

import re
from datetime import datetime

from comparison.scorer import ParagraphAnalysis
from ai_detection.ai_scorer import AIAnalysisResult
from config import METHODOLOGY_KEYWORDS
from utils.helpers import format_percentage


def detect_methodology_paragraph(text: str) -> tuple[bool, list[str]]:
    """
    Detecta se um parágrafo descreve procedimentos metodológicos/protocolo.

    Returns:
        (is_methodology, keywords_found)
    """
    text_lower = text.lower()
    found = [kw for kw in METHODOLOGY_KEYWORDS if kw in text_lower]
    # Considerar metodologia se 2+ keywords encontradas
    return len(found) >= 2, found


def generate_llm_report(
    filename: str,
    analyzed_paragraphs: list[ParagraphAnalysis],
    ai_results: dict[int, AIAnalysisResult] | None = None,
    academic_mode: bool = False,
) -> str:
    """
    Gera relatório em texto plano otimizado para colar em uma LLM.

    O relatório inclui:
    - Resumo geral
    - Detalhamento por parágrafo
    - Detecção de linguagem de protocolo
    - Sugestões de melhoria
    - Prompt sugerido para a LLM
    """
    now = datetime.now().strftime("%d/%m/%Y %H:%M")
    lines: list[str] = []

    # ── Cabeçalho ──
    lines.append("=" * 70)
    lines.append("RELATÓRIO DE ANÁLISE — DETECTOR DE PLÁGIO + IA")
    lines.append(f"Arquivo: {filename}")
    lines.append(f"Data: {now}")
    lines.append(f"Modo: {'Acadêmico' if academic_mode else 'Normal'}")
    lines.append("=" * 70)
    lines.append("")

    # ── Resumo geral ──
    scores_plag = [
        a.best_result.final_score
        for a in analyzed_paragraphs if a.best_result
    ]
    overall_plag = sum(scores_plag) / len(scores_plag) if scores_plag else 0

    ai_scores = []
    if ai_results:
        ai_scores = [r.ai_score for r in ai_results.values()]
    overall_ai = sum(ai_scores) / len(ai_scores) if ai_scores else 0

    # Contar parágrafos com problemas
    flagged_plag = sum(
        1 for a in analyzed_paragraphs
        if a.best_result and a.best_result.risk_key in ("attention", "possible", "high")
    )
    flagged_ai = sum(1 for s in ai_scores if s >= 30)

    # Contar parágrafos de metodologia
    methodology_count = 0
    for a in analyzed_paragraphs:
        is_meth, _ = detect_methodology_paragraph(a.paragraph_text)
        if is_meth:
            methodology_count += 1

    lines.append("RESUMO GERAL")
    lines.append("-" * 40)
    lines.append(f"Parágrafos analisados: {len(analyzed_paragraphs)}")
    lines.append(f"Similaridade média (plágio): {format_percentage(overall_plag)}")
    lines.append(f"Indícios de IA média: {format_percentage(overall_ai)}")
    lines.append(f"Parágrafos com atenção (plágio): {flagged_plag}")
    lines.append(f"Parágrafos com indícios de IA: {flagged_ai}")
    lines.append(f"Parágrafos de metodologia/protocolo: {methodology_count}")
    lines.append("")

    if methodology_count > 0:
        lines.append(
            "⚠️ NOTA: Parágrafos marcados como [METODOLOGIA/PROTOCOLO] descrevem "
            "procedimentos acadêmicos padrão. A similaridade com outras fontes é "
            "ESPERADA nesses trechos, pois metodologias seguem convenções comuns. "
            "Esses parágrafos merecem menos atenção quanto a plágio, mas podem "
            "ser melhorados com linguagem mais autoral."
        )
        lines.append("")

    # ── Detalhamento por parágrafo ──
    lines.append("=" * 70)
    lines.append("DETALHAMENTO POR PARÁGRAFO")
    lines.append("=" * 70)

    for a in analyzed_paragraphs:
        if not a.best_result:
            continue

        r = a.best_result
        ai = ai_results.get(a.paragraph_index) if ai_results else None
        is_meth, meth_keywords = detect_methodology_paragraph(a.paragraph_text)

        lines.append("")
        lines.append("-" * 70)

        # Header
        page_info = f" | Página {a.page}" if a.page else ""
        meth_tag = " [METODOLOGIA/PROTOCOLO]" if is_meth else ""
        lines.append(f"§{a.paragraph_index}{page_info}{meth_tag}")
        lines.append("-" * 70)

        # Texto (truncado)
        text_preview = a.paragraph_text[:500]
        if len(a.paragraph_text) > 500:
            text_preview += "..."
        lines.append(f"TEXTO: {text_preview}")
        lines.append("")

        # Scores
        lines.append(f"  Plágio: {format_percentage(r.final_score)} "
                     f"(Fuzzy: {format_percentage(r.fuzzy_score)} | "
                     f"TF-IDF: {format_percentage(r.tfidf_score)} | "
                     f"Semântica: {format_percentage(r.semantic_score)})")
        lines.append(f"  Risco plágio: {r.risk_icon} {r.risk_label}")

        if ai:
            lines.append(f"  Indícios IA: {format_percentage(ai.ai_score)} — {ai.risk_label}")
            lines.append(f"    Estatístico: {format_percentage(ai.statistical_score)} | "
                        f"Estilométrico: {format_percentage(ai.stylometric_score)} | "
                        f"Burstiness: {format_percentage(ai.burstiness_score)} | "
                        f"Especificidade: {format_percentage(ai.specificity_score)}")
            if ai.citation_count > 0 or ai.data_count > 0:
                lines.append(f"    Citações: {ai.citation_count} | Dados concretos: {ai.data_count}")

        # Fonte encontrada
        if r.url and r.final_score >= 30:
            lines.append(f"  Fonte: {r.title or r.url}")
            lines.append(f"  URL: {r.url}")
            if r.best_match_text:
                match_preview = r.best_match_text[:300]
                lines.append(f"  Trecho similar: {match_preview}")

        # Tipo de similaridade
        if r.similarity_type:
            lines.append(f"  Tipo: {r.similarity_type}")

        lines.append("")

        # ── Análise e sugestões ──
        lines.append("  ANÁLISE:")

        if is_meth:
            lines.append(
                "  → Este parágrafo descreve procedimentos metodológicos padrão. "
                "A similaridade com outras fontes é esperada — metodologias "
                "acadêmicas seguem convenções comuns."
            )
            lines.append(
                f"    Termos de protocolo encontrados: {', '.join(meth_keywords[:6])}"
            )
            lines.append(
                "  → SUGESTÃO: Reescreva com mais especificidade do SEU estudo. "
                "Em vez de descrever a metodologia de forma genérica, inclua "
                "detalhes concretos: quais bases foram consultadas, em quais "
                "datas, com quais descritores exatos, quantos resultados foram "
                "encontrados em cada etapa."
            )
        else:
            # Sugestões baseadas nos scores
            if r.final_score >= 60:
                lines.append(
                    "  → ATENÇÃO: Alta similaridade com fonte. "
                    "Este trecho pode precisar de citação direta "
                    "ou reformulação substancial."
                )
                lines.append(
                    "  → SUGESTÃO: Reescreva com suas próprias palavras, "
                    "adicione sua interpretação dos dados e cite a fonte "
                    "se estiver se baseando nela."
                )
            elif r.final_score >= 40:
                lines.append(
                    "  → Similaridade moderada. Verifique se há trechos "
                    "que precisam de citação ou paráfrase mais elaborada."
                )
                lines.append(
                    "  → SUGESTÃO: Diversifique o vocabulário, adicione "
                    "exemplos do seu contexto específico e desenvolva "
                    "argumentos com mais profundidade."
                )
            else:
                lines.append("  → Baixa similaridade com fontes públicas.")

        # Sugestões de IA
        if ai and ai.ai_score >= 30:
            lines.append("")
            lines.append("  INDÍCIOS DE IA:")
            lines.append(f"  → {ai.explanation}")
            if ai.found_phrases:
                phrases_str = '", "'.join(ai.found_phrases[:5])
                lines.append(f'  → Expressões genéricas: "{phrases_str}"')
            if ai.recommendation:
                lines.append(f"  → {ai.recommendation}")

        lines.append("")

    # ── Resumo de ações ──
    lines.append("=" * 70)
    lines.append("RESUMO DE AÇÕES RECOMENDADAS")
    lines.append("=" * 70)

    action_paragraphs = {
        "reescrever": [],
        "verificar": [],
        "humanizar": [],
        "ok": [],
    }

    for a in analyzed_paragraphs:
        if not a.best_result:
            continue
        r = a.best_result
        ai = ai_results.get(a.paragraph_index) if ai_results else None

        if r.final_score >= 60:
            action_paragraphs["reescrever"].append(a.paragraph_index)
        elif r.final_score >= 40:
            action_paragraphs["verificar"].append(a.paragraph_index)
        elif ai and ai.ai_score >= 50:
            action_paragraphs["humanizar"].append(a.paragraph_index)
        else:
            action_paragraphs["ok"].append(a.paragraph_index)

    if action_paragraphs["reescrever"]:
        paras = ", ".join(f"§{p}" for p in action_paragraphs["reescrever"])
        lines.append(f"🚨 REESCREVER (alta similaridade): {paras}")
    if action_paragraphs["verificar"]:
        paras = ", ".join(f"§{p}" for p in action_paragraphs["verificar"])
        lines.append(f"⚠️ VERIFICAR (similaridade moderada): {paras}")
    if action_paragraphs["humanizar"]:
        paras = ", ".join(f"§{p}" for p in action_paragraphs["humanizar"])
        lines.append(f"🤖 HUMANIZAR (indícios de IA): {paras}")
    if action_paragraphs["ok"]:
        paras = ", ".join(f"§{p}" for p in action_paragraphs["ok"])
        lines.append(f"✅ OK (sem problemas): {paras}")

    # ── Prompt sugerido para LLM ──
    lines.append("")
    lines.append("=" * 70)
    lines.append("PROMPT SUGERIDO PARA USAR COM UMA LLM")
    lines.append("=" * 70)
    lines.append("")
    lines.append(
        'Cole todo o relatório acima em uma LLM e adicione o seguinte prompt:'
    )
    lines.append("")
    lines.append('---')
    lines.append(
        'Você é um revisor acadêmico. Analise o relatório acima de detecção '
        'de plágio e IA do meu artigo científico. Para cada parágrafo com '
        'problemas (similaridade >= 40% ou indícios de IA >= 30%), me dê:'
    )
    lines.append('1. O que exatamente precisa ser mudado')
    lines.append('2. Uma sugestão concreta de reescrita que mantenha o sentido')
    lines.append(
        '3. Se o parágrafo é de METODOLOGIA/PROTOCOLO, sugira formas de '
        'torná-lo mais específico ao meu estudo sem perder o rigor científico'
    )
    lines.append(
        '4. Se há indícios de IA, sugira formas de humanizar o texto '
        '(adicionar voz autoral, exemplos concretos, referências específicas)'
    )
    lines.append(
        'Priorize os parágrafos marcados como REESCREVER e VERIFICAR.'
    )
    lines.append('---')
    lines.append("")

    return "\n".join(lines)
