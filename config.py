"""
Configurações e constantes do Detector de Plágio.
Todos os parâmetros ajustáveis estão centralizados aqui.
"""

# ──────────────────────────────────────────────
# Upload
# ──────────────────────────────────────────────
MAX_FILE_SIZE_MB = 10
ALLOWED_EXTENSIONS = ["pdf", "docx"]

# ──────────────────────────────────────────────
# Parágrafos
# ──────────────────────────────────────────────
MIN_PARAGRAPH_WORDS = 40
MAX_PARAGRAPHS_FAST = 20
MAX_PARAGRAPHS_DETAILED = 40

# ──────────────────────────────────────────────
# Busca
# ──────────────────────────────────────────────
SEARCHES_PER_PARAGRAPH_FAST = 1
SEARCHES_PER_PARAGRAPH_DETAILED = 2
RESULTS_PER_SEARCH_FAST = 3
RESULTS_PER_SEARCH_DETAILED = 5
PAGE_TIMEOUT_FAST = 8
PAGE_TIMEOUT_DETAILED = 12
SEARCH_DELAY_SECONDS = 1.5  # delay entre buscas para evitar rate limit

# ──────────────────────────────────────────────
# Comparação - Janelas de texto
# ──────────────────────────────────────────────
SOURCE_WINDOW_SIZE = 150       # palavras por bloco
SOURCE_WINDOW_OVERLAP = 50     # sobreposição entre blocos

# ──────────────────────────────────────────────
# Pesos do score
# ──────────────────────────────────────────────
# Com análise semântica
WEIGHT_FUZZY_WITH_SEMANTIC = 0.40
WEIGHT_TFIDF_WITH_SEMANTIC = 0.35
WEIGHT_SEMANTIC = 0.25

# Sem análise semântica
# Fuzzy reduzido: token_set_ratio inflava scores em textos temáticos
WEIGHT_FUZZY_WITHOUT_SEMANTIC = 0.45
WEIGHT_TFIDF_WITHOUT_SEMANTIC = 0.55

# ──────────────────────────────────────────────
# Classificação de risco
# ──────────────────────────────────────────────
RISK_THRESHOLDS = {
    "low": (0, 44),
    "attention": (45, 64),
    "possible": (65, 79),
    "high": (80, 100),
}

RISK_LABELS = {
    "low": "Baixo risco",
    "attention": "Atenção",
    "possible": "Possível plágio",
    "high": "Forte suspeita",
}

RISK_COLORS = {
    "low": "#2ecc71",
    "attention": "#f1c40f",
    "possible": "#e67e22",
    "high": "#e74c3c",
}

RISK_ICONS = {
    "low": "✅",
    "attention": "⚠️",
    "possible": "🔶",
    "high": "🚨",
}

# ──────────────────────────────────────────────
# Modelo semântico (opcional)
# ──────────────────────────────────────────────
SEMANTIC_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# ──────────────────────────────────────────────
# Stopwords em português (lista compacta)
# ──────────────────────────────────────────────
STOPWORDS_PT = {
    "a", "à", "ao", "aos", "as", "às", "ante", "após", "até",
    "com", "como", "contra", "da", "das", "de", "del", "desde",
    "do", "dos", "e", "é", "ela", "elas", "ele", "eles", "em",
    "entre", "era", "essa", "essas", "esse", "esses", "esta",
    "estas", "este", "estes", "eu", "foi", "for", "foram", "ha",
    "há", "isso", "isto", "já", "la", "lá", "lhe", "lhes", "lo",
    "mais", "mas", "me", "mesma", "mesmo", "meu", "minha", "muito",
    "na", "nas", "não", "nem", "no", "nos", "nós", "nossa", "nosso",
    "num", "numa", "o", "onde", "os", "ou", "para", "pela", "pelas",
    "pelo", "pelos", "per", "perante", "pode", "por", "porém",
    "quando", "que", "quem", "qual", "se", "sem", "ser", "será",
    "seu", "sua", "são", "só", "sob", "sobre", "sua", "suas",
    "também", "te", "tem", "ter", "toda", "todas", "todo", "todos",
    "tu", "tua", "tudo", "um", "uma", "umas", "uns", "vai", "vão",
    "você", "vocês", "vos", "vossa",
    # Artigos e preposições curtos extras
    "the", "of", "and", "in", "to", "is", "it", "that", "was",
    "for", "on", "are", "with", "this", "be", "an", "by", "not",
}

# ──────────────────────────────────────────────
# Padrões para ignorar parágrafos
# ──────────────────────────────────────────────
IGNORE_PATTERNS = [
    r"^referências\s*bibliográficas?",
    r"^bibliography",
    r"^references$",
    r"^agradecimentos?$",
    r"^acknowledgements?$",
    r"^sumário$",
    r"^abstract$",
    r"^resumo$",
    r"^palavras[- ]chave",
    r"^keywords?",
    r"^índice$",
    r"^table of contents$",
    r"^lista de figuras$",
    r"^lista de tabelas$",
    r"^apêndice",
    r"^anexo",
]

# ──────────────────────────────────────────────
# Detecção de linguagem de protocolo/metodologia
# Parágrafos que contêm essas expressões descrevem
# procedimentos padrão — similaridade é esperada
# ──────────────────────────────────────────────
METHODOLOGY_KEYWORDS = [
    "revisão bibliográfica",
    "revisão sistemática",
    "revisão integrativa",
    "revisão narrativa",
    "revisão de literatura",
    "metanálise",
    "meta-análise",
    "metodologia",
    "delineamento metodológico",
    "corpus documental",
    "critérios de inclusão",
    "critérios de exclusão",
    "critérios de elegibilidade",
    "coleta de dados",
    "análise de dados",
    "procedimentos metodológicos",
    "desenho do estudo",
    "amostra",
    "amostragem",
    "instrumento de pesquisa",
    "comitê de ética",
    "tcle",
    "termo de consentimento",
    "fluxograma de seleção",
    "protocolo de pesquisa",
    "base de dados",
    "pubmed",
    "scielo",
    "lilacs",
    "descritores",
    "palavras-chave",
    "busca nas bases",
    "indexados nas bases",
    "pertinência temática",
    "risco de viés",
    "avaliação padronizada",
    "organização temática",
]
# ──────────────────────────────────────────────
# Detecção de IA — Pesos do score
# ──────────────────────────────────────────────
# Sem perplexidade (modo rápido)
AI_WEIGHT_STATISTICAL = 0.25
AI_WEIGHT_STYLOMETRIC = 0.25
AI_WEIGHT_BURSTINESS = 0.20
AI_WEIGHT_GENERIC_PHRASES = 0.15
AI_WEIGHT_REPETITION = 0.15

# Com perplexidade (modo detalhado)
AI_WEIGHT_PERPLEXITY = 0.25
AI_WEIGHT_STATISTICAL_PPL = 0.20
AI_WEIGHT_STYLOMETRIC_PPL = 0.20
AI_WEIGHT_BURSTINESS_PPL = 0.15
AI_WEIGHT_GENERIC_PHRASES_PPL = 0.10
AI_WEIGHT_REPETITION_PPL = 0.10

# ──────────────────────────────────────────────
# Detecção de IA — Classificação
# ──────────────────────────────────────────────
AI_RISK_THRESHOLDS = {
    "ai_low": (0, 30),
    "ai_mild": (30, 50),
    "ai_moderate": (50, 70),
    "ai_high": (70, 100),
}

AI_RISK_LABELS = {
    "ai_low": "Poucos indícios",
    "ai_mild": "Indícios leves",
    "ai_moderate": "Indícios moderados",
    "ai_high": "Fortes indícios",
}

AI_RISK_COLORS = {
    "ai_low": "#2ecc71",
    "ai_mild": "#f1c40f",
    "ai_moderate": "#e67e22",
    "ai_high": "#e74c3c",
}

AI_RISK_ICONS = {
    "ai_low": "✅",
    "ai_mild": "⚠️",
    "ai_moderate": "🔶",
    "ai_high": "🤖",
}

# ──────────────────────────────────────────────
# Detecção de IA — Expressões genéricas típicas
# ──────────────────────────────────────────────
# STRONG = formulações que são MUITO mais comuns em IA do que em escrita humana
# MILD   = existem em textos acadêmicos legítimos, peso reduzido no modo acadêmico
AI_GENERIC_PHRASES_STRONG = [
    "é importante destacar que",
    "vale ressaltar que",
    "vale destacar que",
    "é fundamental compreender",
    "é essencial compreender",
    "é crucial entender",
    "cabe destacar que",
    "convém ressaltar que",
    "na sociedade contemporânea",
    "no mundo contemporâneo",
    "na era digital",
    "em um mundo cada vez mais",
    "desempenha um papel fundamental",
    "desempenha um papel crucial",
    "desempenha um papel importante",
    "tem se mostrado cada vez mais",
    "torna-se cada vez mais relevante",
    "assume uma importância crescente",
    "diversos fatores contribuem",
    "diversos aspectos devem ser considerados",
    "à luz do que foi apresentado",
    "tendo em vista o exposto",
]

AI_GENERIC_PHRASES_MILD = [
    # Comuns em textos acadêmicos legítimos — peso reduzido
    "nesse contexto",
    "nesse sentido",
    "nessa perspectiva",
    "no cenário atual",
    "no contexto atual",
    "além disso",
    "dessa forma",
    "desse modo",
    "sendo assim",
    "por outro lado",
    "em contrapartida",
    "em suma",
    "portanto",
    "consequentemente",
    "conclui-se que",
    "é possível concluir que",
    "pode-se afirmar que",
    "diante do exposto",
    "é importante notar que",
    "é relevante mencionar",
    "diante desse cenário",
    "em síntese",
]

# Lista completa (compatibilidade)
AI_GENERIC_PHRASES = AI_GENERIC_PHRASES_STRONG + AI_GENERIC_PHRASES_MILD

# ──────────────────────────────────────────────
# Detecção de IA — Conectores argumentativos
# ──────────────────────────────────────────────
AI_CONNECTORS = {
    "além disso", "portanto", "dessa forma", "desse modo", "sendo assim",
    "no entanto", "entretanto", "contudo", "todavia", "por outro lado",
    "em contrapartida", "consequentemente", "por conseguinte", "ademais",
    "outrossim", "em suma", "em síntese", "enfim", "finalmente",
    "primeiramente", "em primeiro lugar", "em segundo lugar",
    "por fim", "nesse sentido", "nessa perspectiva", "assim sendo",
    "diante disso", "posto isso", "vale ressaltar", "cabe destacar",
    "é importante", "é fundamental", "é essencial", "é crucial",
}

# ──────────────────────────────────────────────
# Detecção de IA — Modelo de perplexidade
# ──────────────────────────────────────────────
PERPLEXITY_MODEL_NAME = "pierreguillou/gpt2-small-portuguese"
PERPLEXITY_MAX_LENGTH = 1024  # context window do GPT-2

# ──────────────────────────────────────────────
# Detecção de IA — Limiares de sinais
# ──────────────────────────────────────────────
AI_MIN_SENTENCES_FOR_ANALYSIS = 3
AI_BURSTINESS_LOW_THRESHOLD = 0.3
AI_LEXICAL_DIVERSITY_HIGH = 0.85
AI_LEXICAL_DIVERSITY_LOW = 0.35
AI_REPETITION_SIMILARITY_THRESHOLD = 0.80

# ──────────────────────────────────────────────
# Modo acadêmico — Ajustes para textos formais
# ──────────────────────────────────────────────
# No modo acadêmico: conectores e tom formal são ESPERADOS,
# então o peso deles cai. Focamos em sinais que REALMENTE
# diferenciam humano de IA em contexto acadêmico:
# - ausência de citações/referências
# - ausência de dados concretos
# - redundância semântica
# - especificidade baixa
# - uniformidade excessiva de estrutura

# Pesos acadêmicos (sem perplexidade)
AI_ACADEMIC_WEIGHT_STATISTICAL = 0.20
AI_ACADEMIC_WEIGHT_STYLOMETRIC = 0.10   # reduzido — estilo formal é normal
AI_ACADEMIC_WEIGHT_BURSTINESS = 0.15    # reduzido — acadêmico é mais uniforme
AI_ACADEMIC_WEIGHT_SPECIFICITY = 0.30   # NOVO — citações, dados, especificidade
AI_ACADEMIC_WEIGHT_REPETITION = 0.25    # aumentado — redundância é bom sinal de IA

# Pesos acadêmicos (com perplexidade)
AI_ACADEMIC_WEIGHT_PERPLEXITY_PPL = 0.15     # reduzido — acadêmico tem PPL baixa naturalmente
AI_ACADEMIC_WEIGHT_STATISTICAL_PPL = 0.15
AI_ACADEMIC_WEIGHT_STYLOMETRIC_PPL = 0.08
AI_ACADEMIC_WEIGHT_BURSTINESS_PPL = 0.12
AI_ACADEMIC_WEIGHT_SPECIFICITY_PPL = 0.28
AI_ACADEMIC_WEIGHT_REPETITION_PPL = 0.22

# Limiares recalibrados para acadêmico
AI_ACADEMIC_BURSTINESS_LOW_THRESHOLD = 0.20  # acadêmico é naturalmente mais uniforme
AI_ACADEMIC_CONNECTOR_DENSITY_THRESHOLD = 2.0  # conectores são esperados
AI_ACADEMIC_MIN_PHRASES_FOR_FLAG = 5  # precisa de mais expressões para marcar

# ──────────────────────────────────────────────
# Detecção de IA — Indicadores de especificidade
# (sinais que REDUZEM suspeita de IA)
# ──────────────────────────────────────────────
SPECIFICITY_CITATION_PATTERNS = [
    r"\([A-ZÀ-Ÿ][a-zà-ÿ]+,?\s*\d{4}\)",                     # (Silva, 2023) ou (Silva 2023)
    r"\([A-ZÀ-Ÿ][a-zà-ÿ]+\s+et\s+al\.?,?\s*\d{4}\)",        # (Oliveira et al., 2022)
    r"\([A-ZÀ-Ÿ][a-zà-ÿ]+\s+e\s+[A-ZÀ-Ÿ][a-zà-ÿ]+,?\s*\d{4}\)",  # (Santos e Lima, 2021)
    r"\([A-ZÀ-Ÿ][a-zà-ÿ]+\s+&\s+[A-ZÀ-Ÿ][a-zà-ÿ]+,?\s*\d{4}\)",  # (Silva & Santos, 2023)
    r"(?:[Ss]egundo|[Cc]onforme|[Dd]e acordo com|[Pp]ara)\s+[A-ZÀ-Ÿ][a-zà-ÿ]+\s*\(\d{4}\)",  # Segundo Silva (2023)
    r"(?:[Ss]egundo|[Cc]onforme|[Dd]e acordo com|[Pp]ara)\s+[A-ZÀ-Ÿ][a-zà-ÿ]+",  # Segundo Silva
    r"[Aa]pud\s+[A-ZÀ-Ÿ]",
    r"(?:corrobora[mr]?|confirm(?:am?|ou)|ratific(?:am?|ou))\s+(?:os\s+)?(?:achados|resultados|dados)\s+de\s+[A-ZÀ-Ÿ]",  # corroboram os achados de Silva
]

SPECIFICITY_DATA_PATTERNS = [
    r"\b\d+[.,]\d+\s*%",                    # 45,3%
    r"\bp\s*[<>=]\s*0[.,]\d+",              # p < 0.05
    r"\bn\s*=\s*\d+",                        # n = 150
    r"\b(?:tabela|figura|gráfico|quadro)\s+\d+",  # Tabela 1
    r"\b\d{4}\b",                            # anos (2023)
    r"\b\d+\s*(?:participantes|respondentes|amostras|casos|pacientes)",
    r"\bmédia\s+de\s+\d",
    r"\bcerca de\s+\d",
    r"\bapenas\s+\d",
    r"\bentre\s+\d+\s+e\s+\d+",
]

