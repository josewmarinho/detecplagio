"""
Detector Simples de Possível Plágio + Detecção de IA — Interface Streamlit.
Ponto de entrada principal da aplicação.
"""
from __future__ import annotations

import time
import logging
import streamlit as st

from config import (
    MAX_FILE_SIZE_MB,
    MAX_PARAGRAPHS_FAST,
    MAX_PARAGRAPHS_DETAILED,
    SEARCHES_PER_PARAGRAPH_FAST,
    SEARCHES_PER_PARAGRAPH_DETAILED,
    RESULTS_PER_SEARCH_FAST,
    RESULTS_PER_SEARCH_DETAILED,
    PAGE_TIMEOUT_FAST,
    PAGE_TIMEOUT_DETAILED,
    RISK_COLORS,
    AI_RISK_COLORS,
)
from extractors.pdf_extractor import extract_from_pdf
from extractors.docx_extractor import extract_from_docx
from text_processing.segmenter import segment_text, get_relevant_paragraphs, Paragraph
from search.query_builder import build_queries
from search.web_search import search_paragraph
from search.source_fetcher import fetch_source
from comparison.fuzzy_matcher import quick_fuzzy_check
from comparison.scorer import (
    score_paragraph_against_source,
    ParagraphAnalysis,
    ComparisonResult,
)
from ai_detection.ai_scorer import (
    analyze_paragraph_ai,
    AIAnalysisResult,
    determine_combined_risk,
)
from report.generator import generate_html_report
from report.llm_report import generate_llm_report, detect_methodology_paragraph
from utils.helpers import (
    format_percentage,
    risk_color,
    risk_label,
    risk_icon,
    domain_from_url,
    safe_url,
    classify_risk,
)

# Configuração de logging
logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────
# Configuração da página
# ──────────────────────────────────────────────
st.set_page_config(
    page_title="Detector de Plágio + IA",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ──────────────────────────────────────────────
# CSS customizado
# ──────────────────────────────────────────────
st.markdown("""
<style>
    .main .block-container {
        padding-top: 2rem;
        max-width: 1100px;
    }
    .metric-card {
        background: linear-gradient(135deg, #1a1d2e, #242738);
        border: 1px solid #2d3148;
        border-radius: 12px;
        padding: 1.2rem;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    .metric-card .value {
        font-size: 2rem;
        font-weight: 700;
        line-height: 1.2;
    }
    .metric-card .label {
        font-size: 0.8rem;
        color: #9aa0b4;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        margin-top: 0.3rem;
    }
    .risk-distribution {
        display: flex;
        height: 28px;
        border-radius: 8px;
        overflow: hidden;
        margin: 0.5rem 0 1.5rem 0;
    }
    .risk-segment {
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 0.7rem;
        font-weight: 600;
        color: white;
        min-width: 30px;
    }
    .disclaimer-box {
        background: #1a1d2e;
        border: 1px solid #2d3148;
        border-left: 3px solid #6c5ce7;
        border-radius: 8px;
        padding: 1rem 1.2rem;
        font-size: 0.82rem;
        color: #9aa0b4;
        line-height: 1.5;
        margin: 1rem 0;
    }
    footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────
# Sidebar
# ──────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Configurações")

    analysis_mode = st.radio(
        "Modo de análise",
        ["🚀 Rápido", "🔬 Detalhado"],
        index=0,
        help="Modo rápido analisa menos parágrafos. Modo detalhado é mais abrangente.",
    )
    is_fast = analysis_mode == "🚀 Rápido"

    st.divider()
    st.markdown("#### Análises opcionais")

    use_semantic = st.toggle(
        "🔗 Análise semântica",
        value=False,
        help="Embeddings para detectar paráfrases no plágio e redundância na IA.",
    )

    use_ai_detection = st.toggle(
        "🤖 Detectar possível IA",
        value=True,
        help="Analisa se parágrafos possuem indícios de geração por IA.",
    )

    academic_mode = False
    use_perplexity = False
    if use_ai_detection:
        academic_mode = st.toggle(
            "🎓 Contexto acadêmico",
            value=True,
            help="Calibra a análise para artigos científicos e textos formais. "
                 "Reduz falsos positivos causados por linguagem acadêmica (conectores, "
                 "tom impessoal, formalidade). Prioriza detecção de ausência de "
                 "citações, dados concretos e especificidade.",
        )
        if not is_fast:
            use_perplexity = st.toggle(
                "🧠 Perplexidade (GPT-2 PT)",
                value=False,
                help="Usa modelo GPT-2 treinado em português para medir previsibilidade. "
                     "O modelo (~500MB) será baixado na primeira execução. "
                     "No modo acadêmico, os limiares são recalibrados.",
            )

    st.divider()

    max_paragraphs = st.slider(
        "Máximo de parágrafos",
        min_value=5, max_value=50,
        value=MAX_PARAGRAPHS_FAST if is_fast else MAX_PARAGRAPHS_DETAILED,
        step=5,
    )
    max_results = st.slider(
        "Resultados por busca",
        min_value=1, max_value=8,
        value=RESULTS_PER_SEARCH_FAST if is_fast else RESULTS_PER_SEARCH_DETAILED,
    )

    st.divider()
    st.markdown("### 🔒 Privacidade")
    st.caption(
        "• Nenhum arquivo é salvo permanentemente\n"
        "• Dados existem apenas durante a análise\n"
        "• Buscas via DuckDuckGo\n"
        "• Nenhum dado enviado a serviços proprietários"
    )


# ──────────────────────────────────────────────
# Tela principal
# ──────────────────────────────────────────────
st.markdown(
    "<h1 style='text-align:center; margin-bottom:0.2rem;'>"
    "🔍 Detector Simples de Possível Plágio</h1>",
    unsafe_allow_html=True,
)
st.markdown(
    "<p style='text-align:center; color:#9aa0b4; margin-bottom:2rem;'>"
    "Envie um arquivo PDF ou DOCX para análise por parágrafo: "
    "possíveis trechos copiados e indícios de texto gerado por IA."
    "</p>",
    unsafe_allow_html=True,
)

st.markdown("""
<div class="disclaimer-box">
    <strong>⚠️ Aviso importante:</strong> Esta ferramenta identifica possíveis
    similaridades textuais e padrões associados a IA. Os resultados são <strong>estimativas</strong>
    e devem ser revisados manualmente. Não substitui avaliação acadêmica, editorial ou jurídica.
</div>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────
# Upload
# ──────────────────────────────────────────────
uploaded_file = st.file_uploader(
    "📄 Envie seu arquivo",
    type=["pdf", "docx"],
    help=f"PDF (texto selecionável) ou DOCX. Máximo {MAX_FILE_SIZE_MB} MB.",
)

if uploaded_file is not None:
    file_size_mb = len(uploaded_file.getvalue()) / (1024 * 1024)
    if file_size_mb > MAX_FILE_SIZE_MB:
        st.error(f"❌ Arquivo excede {MAX_FILE_SIZE_MB} MB ({file_size_mb:.1f} MB).")
        st.stop()

    col_btn, col_info = st.columns([1, 3])
    with col_btn:
        start_analysis = st.button(
            "🚀 Analisar" if is_fast else "🔬 Analisar",
            type="primary", use_container_width=True,
        )
    with col_info:
        mode_label = "Rápido" if is_fast else "Detalhado"
        features = []
        if use_semantic:
            features.append("Semântica")
        if use_ai_detection:
            features.append("IA")
        if use_perplexity:
            features.append("Perplexidade")
        feat_str = " + ".join(features) if features else ""
        feat_display = f" + {feat_str}" if feat_str else ""
        st.caption(
            f"Modo: **{mode_label}{feat_display}** | "
            f"Até **{max_paragraphs}** parágrafos | "
            f"**{max_results}** resultados/busca"
        )

    if start_analysis:
        file_bytes = uploaded_file.getvalue()
        file_name = uploaded_file.name
        file_ext = file_name.rsplit(".", 1)[-1].lower()
        searches_per_para = SEARCHES_PER_PARAGRAPH_FAST if is_fast else SEARCHES_PER_PARAGRAPH_DETAILED
        page_timeout = PAGE_TIMEOUT_FAST if is_fast else PAGE_TIMEOUT_DETAILED

        # ==========================================
        # FASE 1: Extração + Segmentação
        # ==========================================
        with st.status("📄 Extraindo texto do documento...", expanded=True) as status:
            st.write("Lendo o arquivo...")
            if file_ext == "pdf":
                extraction = extract_from_pdf(file_bytes)
                if not extraction.has_text:
                    st.error(f"❌ {extraction.error}")
                    st.stop()
                full_text = extraction.full_text
                page_texts = [(p.page_number, p.text) for p in extraction.pages]
                st.write(f"✅ {extraction.total_pages} páginas extraídas")
            else:
                extraction = extract_from_docx(file_bytes)
                if not extraction.has_text:
                    st.error(f"❌ {extraction.error}")
                    st.stop()
                full_text = extraction.full_text
                page_texts = None
                st.write(f"✅ {len(extraction.paragraphs)} parágrafos extraídos")

            st.write("✂️ Separando e filtrando parágrafos...")
            all_paragraphs = segment_text(full_text, page_texts)
            relevant = get_relevant_paragraphs(all_paragraphs, max_paragraphs)
            st.write(
                f"✅ {len(all_paragraphs)} parágrafos encontrados, "
                f"{len(relevant)} selecionados para análise"
            )
            if not relevant:
                st.warning("⚠️ Nenhum parágrafo relevante encontrado.")
                st.stop()
            status.update(label="✅ Texto extraído e processado", state="complete")

        # ==========================================
        # FASE 2: Análise de plágio
        # ==========================================
        analyzed_results: list[ParagraphAnalysis] = []
        progress_bar = st.progress(0, text="🔎 Iniciando análise de plágio...")
        status_container = st.empty()
        total_to_analyze = len(relevant)

        for idx, para in enumerate(relevant):
            progress = (idx + 1) / total_to_analyze
            progress_bar.progress(
                progress,
                text=f"🔎 Plágio — parágrafo {idx + 1}/{total_to_analyze}..."
            )
            status_container.caption(
                f"§{para.index} | {para.word_count} palavras | Página {para.page or '?'}"
            )

            analysis = ParagraphAnalysis(
                paragraph_index=para.index,
                paragraph_text=para.text,
                page=para.page,
                word_count=para.word_count,
                was_analyzed=True,
            )

            queries = build_queries(para.text, max_queries=searches_per_para)
            if queries:
                search_results = search_paragraph(queries, max_results_per_query=max_results)

                # Rankear pelos snippets da busca: baixa primeiro as páginas
                # mais promissoras (aproveita o orçamento de tempo).
                search_results = sorted(
                    search_results,
                    key=lambda sr: quick_fuzzy_check(para.text, sr.snippet or ""),
                    reverse=True,
                )

                best_result: ComparisonResult | None = None
                sources_checked = 0
                for sr in search_results:
                    source = fetch_source(sr.url, timeout=page_timeout)
                    if not source.success or not source.text:
                        # Fallback: se a página falhou mas o snippet já casa
                        # fortemente, use o snippet como evidência mínima.
                        snip = sr.snippet or ""
                        if snip and quick_fuzzy_check(para.text, snip) >= 85:
                            result = score_paragraph_against_source(
                                paragraph=para.text,
                                source_text=snip,
                                source_url=sr.url,
                                source_title=sr.title,
                                use_semantic=use_semantic,
                            )
                            result.from_snippet = True
                            analysis.all_results.append(result)
                            sources_checked += 1
                            if best_result is None or result.final_score > best_result.final_score:
                                best_result = result
                        continue
                    sources_checked += 1
                    result = score_paragraph_against_source(
                        paragraph=para.text,
                        source_text=source.text,
                        source_url=sr.url,
                        source_title=source.title or sr.title,
                        use_semantic=use_semantic,
                    )
                    analysis.all_results.append(result)
                    if best_result is None or result.final_score > best_result.final_score:
                        best_result = result
                analysis.best_result = best_result or ComparisonResult()
                analysis.sources_checked = sources_checked
            else:
                analysis.best_result = ComparisonResult()
                analysis.sources_checked = 0

            analyzed_results.append(analysis)

        progress_bar.progress(1.0, text="✅ Análise de plágio concluída!")
        status_container.empty()

        # ==========================================
        # FASE 3: Análise de IA (se ativada)
        # ==========================================
        ai_results: dict[int, AIAnalysisResult] = {}

        if use_ai_detection:
            ai_progress = st.progress(0, text="🤖 Iniciando análise de IA...")

            for idx, para in enumerate(relevant):
                progress = (idx + 1) / total_to_analyze
                ai_progress.progress(
                    progress,
                    text=f"🤖 IA — parágrafo {idx + 1}/{total_to_analyze}..."
                )

                ai_result = analyze_paragraph_ai(
                    text=para.text,
                    use_perplexity=use_perplexity,
                    use_semantic=use_semantic,
                    academic_mode=academic_mode,
                )
                ai_results[para.index] = ai_result

            ai_progress.progress(1.0, text="✅ Análise de IA concluída!")

        # ==========================================
        # Salvar resultados no session_state
        # (persiste entre reruns causados por downloads)
        # ==========================================
        st.session_state["results"] = {
            "file_name": file_name,
            "all_paragraphs": all_paragraphs,
            "analyzed_results": analyzed_results,
            "ai_results": ai_results,
            "use_ai_detection": use_ai_detection,
            "use_semantic": use_semantic,
            "use_perplexity": use_perplexity,
            "academic_mode": academic_mode,
        }

    # ==========================================
    # FASE 4: Resultados (renderiza de session_state)
    # ==========================================
    if "results" in st.session_state:
        res = st.session_state["results"]
        file_name = res["file_name"]
        all_paragraphs = res["all_paragraphs"]
        analyzed_results = res["analyzed_results"]
        ai_results = res["ai_results"]
        use_ai_detection = res["use_ai_detection"]
        use_semantic = res["use_semantic"]
        use_perplexity = res["use_perplexity"]
        academic_mode = res["academic_mode"]

        st.divider()
        st.markdown("## 📊 Resultados da Análise")

        # ─── Métricas de resumo ───
        flagged_plag = sum(
            1 for a in analyzed_results
            if a.best_result and a.best_result.risk_key in ("attention", "possible", "high")
        )
        flagged_ai = sum(
            1 for r in ai_results.values() if r.ai_score >= 30
        ) if ai_results else 0

        # Parágrafos que NÃO puderam ser verificados (busca/download falharam)
        # não devem entrar na média como se fossem "sem plágio".
        verified_results = [a for a in analyzed_results if a.sources_checked > 0]
        unverified_count = len(analyzed_results) - len(verified_results)

        scores_plag = [
            a.best_result.final_score for a in verified_results if a.best_result
        ]
        overall_plag = sum(scores_plag) / len(scores_plag) if scores_plag else 0.0
        overall_plag_key = classify_risk(overall_plag)

        if use_ai_detection and ai_results:
            ai_scores_list = [r.ai_score for r in ai_results.values()]
            overall_ai = sum(ai_scores_list) / len(ai_scores_list) if ai_scores_list else 0.0

            cols = st.columns(5)
            with cols[0]:
                st.markdown(f'<div class="metric-card"><div class="value">{len(all_paragraphs)}</div><div class="label">Parágrafos</div></div>', unsafe_allow_html=True)
            with cols[1]:
                st.markdown(f'<div class="metric-card"><div class="value">{len(analyzed_results)}</div><div class="label">Analisados</div></div>', unsafe_allow_html=True)
            with cols[2]:
                st.markdown(f'<div class="metric-card"><div class="value">{flagged_plag}</div><div class="label">Plágio suspeito</div></div>', unsafe_allow_html=True)
            with cols[3]:
                plag_color = risk_color(overall_plag_key)
                st.markdown(f'<div class="metric-card"><div class="value" style="color:{plag_color}">{format_percentage(overall_plag)}</div><div class="label">Plágio geral</div></div>', unsafe_allow_html=True)
            with cols[4]:
                ai_color = AI_RISK_COLORS["ai_high"] if overall_ai >= 70 else AI_RISK_COLORS["ai_moderate"] if overall_ai >= 50 else AI_RISK_COLORS["ai_mild"] if overall_ai >= 30 else AI_RISK_COLORS["ai_low"]
                st.markdown(f'<div class="metric-card"><div class="value" style="color:{ai_color}">{format_percentage(overall_ai)}</div><div class="label">Indícios IA</div></div>', unsafe_allow_html=True)
        else:
            cols = st.columns(4)
            with cols[0]:
                st.markdown(f'<div class="metric-card"><div class="value">{len(all_paragraphs)}</div><div class="label">Parágrafos</div></div>', unsafe_allow_html=True)
            with cols[1]:
                st.markdown(f'<div class="metric-card"><div class="value">{len(analyzed_results)}</div><div class="label">Analisados</div></div>', unsafe_allow_html=True)
            with cols[2]:
                st.markdown(f'<div class="metric-card"><div class="value">{flagged_plag}</div><div class="label">Plágio suspeito</div></div>', unsafe_allow_html=True)
            with cols[3]:
                plag_color = risk_color(overall_plag_key)
                st.markdown(f'<div class="metric-card"><div class="value" style="color:{plag_color}">{format_percentage(overall_plag)}</div><div class="label">Plágio geral</div></div>', unsafe_allow_html=True)

        # ─── Barra de distribuição ───
        # Considera apenas parágrafos efetivamente verificados.
        risk_counts = {"low": 0, "attention": 0, "possible": 0, "high": 0}
        for a in verified_results:
            if a.best_result:
                risk_counts[a.best_result.risk_key] = risk_counts.get(a.best_result.risk_key, 0) + 1

        total_analyzed = len(verified_results)
        if total_analyzed > 0:
            bar_html = '<div class="risk-distribution">'
            risk_names = {"low": "Baixo", "attention": "Atenção", "possible": "Possível", "high": "Forte"}
            for key in ["low", "attention", "possible", "high"]:
                count = risk_counts.get(key, 0)
                if count > 0:
                    pct = (count / total_analyzed) * 100
                    bar_html += f'<div class="risk-segment" style="width:{pct:.1f}%;background:{RISK_COLORS[key]}">{count} {risk_names[key]}</div>'
            bar_html += '</div>'
            st.markdown(bar_html, unsafe_allow_html=True)

        if unverified_count > 0:
            st.info(
                f"⚪ {unverified_count} parágrafo(s) **não puderam ser verificados** "
                f"(nenhuma fonte foi encontrada ou baixada — busca offline, rate limit "
                f"ou conteúdo não indexado). Eles **não** entram na média de plágio e "
                f"não significam ausência de plágio."
            )

        # ─── Filtro ───
        st.markdown("### 📋 Detalhamento por Parágrafo")

        if use_ai_detection:
            filter_option = st.radio(
                "Filtrar por:",
                ["Todos", "⚠️ Plágio atenção+", "🤖 IA indícios+", "🚨 Ambos altos"],
                horizontal=True,
            )
        else:
            filter_option = st.radio(
                "Filtrar por:",
                ["Todos", "⚠️ Atenção+", "🔶 Possível plágio+", "🚨 Forte suspeita"],
                horizontal=True,
            )

        # ─── Tabela ───
        table_data = []
        for a in analyzed_results:
            if not a.best_result:
                continue
            r = a.best_result
            ai = ai_results.get(a.paragraph_index) if ai_results else None
            unverified = a.sources_checked == 0

            # Aplicar filtro
            if use_ai_detection:
                if filter_option == "⚠️ Plágio atenção+" and r.risk_key == "low":
                    continue
                elif filter_option == "🤖 IA indícios+" and (ai is None or ai.ai_score < 30):
                    continue
                elif filter_option == "🚨 Ambos altos" and (r.risk_key == "low" or ai is None or ai.ai_score < 50):
                    continue
            else:
                filter_map = {
                    "Todos": {"low", "attention", "possible", "high"},
                    "⚠️ Atenção+": {"attention", "possible", "high"},
                    "🔶 Possível plágio+": {"possible", "high"},
                    "🚨 Forte suspeita": {"high"},
                }
                if r.risk_key not in filter_map.get(filter_option, {"low", "attention", "possible", "high"}):
                    continue

            source_display = domain_from_url(r.url) if r.url and r.final_score >= 30 else "—"

            # Risco geral combinado
            if ai:
                combined_label, _, combined_rec = determine_combined_risk(r.final_score, ai.ai_score)
            else:
                combined_label = r.risk_label
                combined_rec = ""

            # Detectar metodologia
            is_meth, _ = detect_methodology_paragraph(a.paragraph_text)
            meth_tag = "🎓 " if is_meth else ""

            row = {
                "§": f"{meth_tag}{a.paragraph_index}",
                "Pág.": a.page or "—",
                "Plágio": "—" if unverified else format_percentage(r.final_score),
            }
            if use_ai_detection:
                row["IA"] = format_percentage(ai.ai_score) if ai else "—"
                row["Risco"] = "⚪ Não verificado" if unverified else combined_label
                if unverified:
                    row["Ação"] = "Sem fonte para comparar"
                elif is_meth:
                    row["Ação"] = "Protocolo — similaridade esperada"
                else:
                    row["Ação"] = combined_rec[:50] if combined_rec else "—"
            else:
                row["Risco"] = "⚪ Não verificado" if unverified else f"{r.risk_icon} {r.risk_label}"
                row["Fonte"] = "—" if unverified else source_display

            table_data.append(row)

        if table_data:
            st.dataframe(table_data, use_container_width=True, hide_index=True)

        # ─── Cards detalhados ───
        for a in analyzed_results:
            if not a.best_result:
                continue
            r = a.best_result
            ai = ai_results.get(a.paragraph_index) if ai_results else None

            # Mostrar card se plágio >= atenção OU IA >= 30
            show_plag = r.risk_key != "low"
            show_ai = ai is not None and ai.ai_score >= 30

            if filter_option != "Todos":
                if use_ai_detection:
                    if filter_option == "⚠️ Plágio atenção+" and not show_plag:
                        continue
                    elif filter_option == "🤖 IA indícios+" and not show_ai:
                        continue
                    elif filter_option == "🚨 Ambos altos" and not (show_plag and show_ai):
                        continue
                else:
                    filter_map = {
                        "⚠️ Atenção+": {"attention", "possible", "high"},
                        "🔶 Possível plágio+": {"possible", "high"},
                        "🚨 Forte suspeita": {"high"},
                    }
                    if r.risk_key not in filter_map.get(filter_option, set()):
                        continue

            if not show_plag and not show_ai:
                continue

            # Header
            page_info = f" — Página {a.page}" if a.page else ""
            parts = []
            if show_plag:
                parts.append(f"Plágio: **{format_percentage(r.final_score)}**")
            if show_ai and ai:
                parts.append(f"IA: **{format_percentage(ai.ai_score)}**")
            scores_str = " | ".join(parts)

            if ai:
                combined_label, combined_color, _ = determine_combined_risk(r.final_score, ai.ai_score)
            else:
                combined_label = r.risk_label
                combined_color = risk_color(r.risk_key)

            header = f"{r.risk_icon} §{a.paragraph_index}{page_info} — {scores_str}"

            with st.expander(header, expanded=(r.risk_key in ("possible", "high") or (ai and ai.ai_score >= 50))):
                # Texto original
                color = combined_color
                st.markdown(
                    f'<div style="background:#1a1d2e;padding:1rem;border-radius:8px;'
                    f'border-left:3px solid {color};font-size:0.85rem;color:#e8eaed;'
                    f'line-height:1.6">{a.paragraph_text[:800]}</div>',
                    unsafe_allow_html=True,
                )

                # Tabs de conteúdo
                if show_plag and show_ai:
                    tab_plag, tab_ai = st.tabs(["📋 Plágio", "🤖 Detecção de IA"])
                elif show_plag:
                    tab_plag = st.container()
                    tab_ai = None
                else:
                    tab_plag = None
                    tab_ai = st.container()

                # ─── Tab Plágio ───
                if tab_plag and show_plag:
                    with tab_plag:
                        if r.best_match_text and r.final_score >= 30:
                            st.markdown("**Trecho encontrado na fonte:**")
                            st.markdown(
                                f'<div style="background:#242738;padding:1rem;border-radius:8px;'
                                f'font-size:0.85rem;color:#9aa0b4;line-height:1.6">'
                                f'{r.best_match_text}</div>',
                                unsafe_allow_html=True,
                            )

                        sc1, sc2, sc3, sc4 = st.columns(4)
                        with sc1:
                            st.metric("Fuzzy", format_percentage(r.fuzzy_score))
                        with sc2:
                            st.metric("TF-IDF", format_percentage(r.tfidf_score))
                        with sc3:
                            st.metric("Trechos idênticos", format_percentage(r.containment_score))
                        with sc4:
                            st.metric("Semântica", format_percentage(r.semantic_score) if use_semantic else "N/A")

                        if r.final_score >= 30:
                            st.info(f"**Tipo:** {r.similarity_type}")
                        if r.from_snippet:
                            st.caption("ℹ️ Evidência baseada no trecho de busca (a página não pôde ser baixada).")
                        if r.url and r.final_score >= 30:
                            st.markdown(f"**Fonte:** [{r.title or domain_from_url(r.url)}]({safe_url(r.url)})")
                        if r.risk_key != "low":
                            st.warning(f"💡 {r.recommendation}")

                # ─── Tab IA ───
                if tab_ai and show_ai and ai:
                    with tab_ai:
                        # Score de IA
                        st.markdown(
                            f'<div style="background:#242738;padding:0.8rem 1.2rem;border-radius:8px;'
                            f'border-left:3px solid {ai.risk_color};margin-bottom:1rem">'
                            f'<strong style="color:{ai.risk_color}">{ai.risk_icon} {ai.risk_label}</strong>'
                            f' — {format_percentage(ai.ai_score)} de indícios</div>',
                            unsafe_allow_html=True,
                        )

                        # Sinais detectados
                        if ai.signals:
                            st.markdown("**Sinais detectados:**")
                            for signal in ai.signals[:6]:
                                st.markdown(f"- {signal}")

                        # Expressões genéricas encontradas
                        if ai.found_phrases:
                            with st.popover(f"📝 {len(ai.found_phrases)} expressões genéricas"):
                                for phrase in ai.found_phrases:
                                    st.markdown(f'- *"{phrase}"*')

                        # Scores individuais
                        mc1, mc2, mc3, mc4, mc5 = st.columns(5)
                        with mc1:
                            st.metric("Estatístico", format_percentage(ai.statistical_score))
                        with mc2:
                            st.metric("Estilométrico", format_percentage(ai.stylometric_score))
                        with mc3:
                            st.metric("Burstiness", format_percentage(ai.burstiness_score))
                        with mc4:
                            st.metric("Especificidade", format_percentage(ai.specificity_score))
                        with mc5:
                            if use_perplexity and ai.perplexity_value is not None:
                                st.metric("Perplexidade", f"{ai.perplexity_value:.0f}")
                            else:
                                st.metric("Repetição", format_percentage(ai.repetition_score))

                        # Info de citações/dados (se modo acadêmico)
                        if academic_mode:
                            cite_info = f"📚 {ai.citation_count} citações | 📊 {ai.data_count} dados concretos"
                            if ai.citation_count > 0 or ai.data_count > 0:
                                st.success(cite_info)
                            else:
                                st.warning(f"{cite_info} — texto genérico sem referências específicas")

                        # Explicação
                        st.markdown(f"**Explicação:** {ai.explanation}")

                        # Recomendação
                        if ai.ai_score >= 30:
                            st.warning(f"💡 {ai.recommendation}")

                # Risco combinado
                if ai and (show_plag or show_ai):
                    combined_label, combined_color, combined_rec = determine_combined_risk(
                        r.final_score, ai.ai_score
                    )
                    if combined_label not in ("Baixo",):
                        st.markdown(
                            f'<div style="background:#1a1d2e;padding:0.8rem;border-radius:8px;'
                            f'border:1px solid {combined_color};margin-top:0.5rem;font-size:0.85rem">'
                            f'<strong style="color:{combined_color}">Risco geral: {combined_label}</strong>'
                            f' — {combined_rec}</div>',
                            unsafe_allow_html=True,
                        )

        # ─── Relatório ───
        st.divider()
        st.markdown("### 📥 Relatórios")

        html_report = generate_html_report(
            filename=file_name,
            all_paragraphs=[
                ParagraphAnalysis(
                    paragraph_index=p.index, paragraph_text=p.text,
                    page=p.page, word_count=p.word_count,
                )
                for p in all_paragraphs
            ],
            analyzed_paragraphs=analyzed_results,
            ai_results=ai_results if use_ai_detection else None,
        )

        # Relatório LLM
        llm_report = generate_llm_report(
            filename=file_name,
            analyzed_paragraphs=analyzed_results,
            ai_results=ai_results if use_ai_detection else None,
            academic_mode=academic_mode,
        )

        # Contagem de parágrafos de metodologia
        meth_count = sum(
            1 for a in analyzed_results
            if detect_methodology_paragraph(a.paragraph_text)[0]
        )

        col_html, col_llm = st.columns(2)
        with col_html:
            st.download_button(
                label="📥 Relatório HTML",
                data=html_report,
                file_name=f"relatorio_{file_name.rsplit('.', 1)[0]}.html",
                mime="text/html",
                use_container_width=True,
                key="download_html",
            )
        with col_llm:
            st.download_button(
                label="📥 Relatório LLM (.txt)",
                data=llm_report.encode("utf-8"),
                file_name=f"relatorio_llm_{file_name.rsplit('.', 1)[0]}.txt",
                mime="application/octet-stream",
                use_container_width=True,
                key="download_llm",
            )

        # ── Relatório para colar na LLM ──
        st.markdown("#### 🤖 Relatório para colar em uma LLM")
        if meth_count > 0:
            st.info(
                f"🎓 {meth_count} parágrafo(s) detectado(s) como metodologia/protocolo. "
                f"A similaridade nesses trechos é esperada — metodologias acadêmicas "
                f"seguem convenções comuns e sempre terão vocabulário parecido."
            )
        st.caption(
            "Copie o texto abaixo e cole no ChatGPT, Gemini ou Claude "
            "junto com o prompt sugerido no final."
        )

        # Botão de copiar via JavaScript
        import html as html_module
        escaped_report = html_module.escape(llm_report).replace("\n", "\\n").replace("'", "\\'")
        copy_js = f"""
        <button onclick="
            navigator.clipboard.writeText('{escaped_report}'.replace(/\\\\n/g, '\\n')).then(function() {{
                var btn = document.getElementById('copyBtn');
                btn.innerText = '✅ Copiado!';
                btn.style.background = '#27ae60';
                setTimeout(function() {{
                    btn.innerText = '📋 Copiar relatório completo';
                    btn.style.background = '#6c5ce7';
                }}, 2000);
            }}).catch(function() {{
                var ta = document.getElementById('llmReport');
                ta.select();
                document.execCommand('copy');
                var btn = document.getElementById('copyBtn');
                btn.innerText = '✅ Copiado!';
                btn.style.background = '#27ae60';
                setTimeout(function() {{
                    btn.innerText = '📋 Copiar relatório completo';
                    btn.style.background = '#6c5ce7';
                }}, 2000);
            }});
        " id="copyBtn" style="
            background: #6c5ce7;
            color: white;
            border: none;
            padding: 12px 24px;
            border-radius: 8px;
            font-size: 16px;
            font-weight: 600;
            cursor: pointer;
            width: 100%;
            margin-bottom: 12px;
            transition: all 0.2s;
        ">📋 Copiar relatório completo</button>
        """
        st.markdown(copy_js, unsafe_allow_html=True)

        # Text area para visualizar (e como fallback para copiar)
        st.text_area(
            "Relatório completo",
            value=llm_report,
            height=300,
            label_visibility="collapsed",
            key="llm_report_area",
        )

        # Disclaimers
        st.markdown("""
        <div class="disclaimer-box">
            <strong>⚠️ Limitações da análise de plágio:</strong><br>
            • Pode não encontrar fontes não indexadas na web<br>
            • Conteúdos pagos ou protegidos não são acessíveis<br>
            • Pode gerar falsos positivos ou falsos negativos<br>
            • A análise é apenas indicativa — a decisão final deve ser humana
        </div>
        """, unsafe_allow_html=True)

        if use_ai_detection:
            st.markdown("""
            <div class="disclaimer-box">
                <strong>🤖 Limitações da detecção de IA:</strong><br>
                • Não existe detector de IA perfeito<br>
                • Textos humanos formais podem ser flagrados como IA (falsos positivos)<br>
                • Textos de IA podem passar despercebidos (falsos negativos)<br>
                • Textos revisados, traduzidos ou acadêmicos podem confundir o sistema<br>
                • O resultado não deve ser usado como prova isolada
            </div>
            """, unsafe_allow_html=True)

else:
    # Estado vazio
    st.markdown("---")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("#### 📄 1. Envie\nFaça upload de um **PDF** ou **DOCX**.")
    with col2:
        st.markdown("#### 🔍 2. Analise\nBusca plágio e indícios de IA por parágrafo.")
    with col3:
        st.markdown("#### 📊 3. Revise\nVeja resultados e baixe o relatório.")

    st.markdown("---")
    with st.expander("ℹ️ Como funciona?"):
        st.markdown("""
        **Análise de plágio:** Busca trechos na web via DuckDuckGo, compara com fuzzy matching,
        TF-IDF e embeddings semânticos (opcional).

        **Análise de IA:** Avalia 5-6 sinais por parágrafo:
        - 📊 **Estatístico:** uniformidade de frases, diversidade lexical, entropia
        - ✍️ **Estilométrico:** conectores genéricos, expressões típicas de IA, tom impessoal
        - 📈 **Burstiness:** variação natural no ritmo do texto
        - 🔄 **Repetição:** redundância semântica entre frases
        - 🧠 **Perplexidade** (opcional): previsibilidade via modelo GPT-2 português

        **Níveis de risco:**
        - ✅ Baixo | ⚠️ Atenção/Leve | 🔶 Moderado | 🚨/🤖 Forte
        """)

    with st.expander("⚠️ Limitações"):
        st.markdown("""
        **Plágio:** Fontes não indexadas, conteúdos pagos e paráfrases sofisticadas podem
        não ser detectados. Falsos positivos são possíveis.

        **IA:** Nenhum detector de IA é perfeito. Textos acadêmicos formais, traduções e
        textos revisados por IA podem gerar falsos positivos. A análise é indicativa.
        """)
