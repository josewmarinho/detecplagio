# 🔍 Detector Simples de Possível Plágio + Detecção de IA

Ferramenta gratuita, sem banco de dados e sem armazenamento permanente para análise de similaridade textual e detecção de indícios de texto gerado por IA.

O usuário envia um arquivo **PDF** ou **DOCX**, o sistema extrai o texto, divide em parágrafos e analisa:
- **Plágio**: busca trechos semelhantes na web via DuckDuckGo
- **IA**: detecta padrões estatísticos e estilísticos compatíveis com texto gerado por modelos de linguagem

---

## 📋 Pré-requisitos

- **Python 3.10+** (recomendado 3.12+)
- **pip** (gerenciador de pacotes)
- **Git** (para clonar o repositório)
- ~2 GB de espaço em disco (dependências + modelos opcionais)

---

## 🚀 Instalação Local

### 1. Clone o repositório

```bash
git clone https://github.com/josewmarinho/detecplagio.git
cd detecplagio
```

### 2. Crie um ambiente virtual

```bash
python3 -m venv .venv
source .venv/bin/activate  # Linux/Mac
# ou
.venv\Scripts\activate     # Windows
```

### 3. Instale as dependências

```bash
pip install -r requirements.txt
```

### 4. Execute a aplicação

```bash
streamlit run app.py
```

Acesse no navegador: **http://localhost:8501**

---

## 🎯 Como Usar

### Upload

1. Abra a aplicação no navegador
2. Clique em **"Upload"** e selecione um arquivo `.pdf` ou `.docx` (máx. 10 MB)
3. Configure as opções na **sidebar** (modo, análise semântica, detecção de IA)
4. Clique em **"Analisar"**

### Configurações (Sidebar)

| Opção | Descrição |
|:---|:---|
| **Modo Rápido** | Analisa até 20 parágrafos, 3 resultados por busca |
| **Modo Detalhado** | Até 40 parágrafos, 5 resultados, mais abrangente |
| **Análise semântica** | Usa embeddings para detectar paráfrases (mais lento) |
| **Detectar possível IA** | Analisa indícios de texto gerado por IA (ativado por padrão) |
| **Perplexidade (GPT-2 PT)** | Modo detalhado: mede previsibilidade com modelo de linguagem (~500 MB na 1ª vez) |

### Resultados

- **Tabela resumo** com colunas: Plágio %, IA %, Risco Geral, Ação Recomendada
- **Cards detalhados** por parágrafo com tabs (Plágio / IA)
- **Filtros**: todos, plágio alto, IA alta, ambos altos
- **Relatório HTML** para download

---

## ☁️ Hospedagem em Nuvem

**Passo a passo:**

1. **Suba o projeto no GitHub** (repositório público ou privado):
   ```bash
   cd detecplagio
   git init
   git add .
   git commit -m "Detector de plágio + IA"
   git remote add origin https://github.com/SEU_USUARIO/detecplagio.git
   git push -u origin main
   ```

2. **Acesse** [share.streamlit.io](https://share.streamlit.io)

3. **Faça login** com sua conta GitHub

4. **Clique em "New app"** e selecione:
   - Repositório: `SEU_USUARIO/detecplagio`
   - Branch: `main`
   - Main file path: `app.py`

5. **Clique em "Deploy"**

> ⚠️ **Limitações do Streamlit Cloud (plano grátis):**
> - 1 GB de RAM (pode não suportar o modelo de perplexidade GPT-2)
> - Apps públicos ficam em "sleep" após inatividade
> - O modelo `sentence-transformers` pode ser pesado — considere desativar a análise semântica por padrão

**Dica**: Crie um arquivo `.streamlit/config.toml` para configurações de deploy:

```toml
[server]
headless = true
port = 8501
enableCORS = false

[theme]
primaryColor = "#6c5ce7"
backgroundColor = "#0e1117"
secondaryBackgroundColor = "#1a1d2e"
textColor = "#e8eaed"
```

### Opção de hospedagem: Railway (Grátis com limites → Pago)

Plataforma simples com suporte a containers.

1. **Acesse** [railway.app](https://railway.app) e faça login com GitHub

2. **Crie um novo projeto** → "Deploy from GitHub repo"

3. **Selecione o repositório** `detecplagio`

4. **Adicione as variáveis de ambiente:**
   ```
   PORT=8501
   ```

5. **Crie um `Procfile`** na raiz do projeto:
   ```
   web: streamlit run app.py --server.port $PORT --server.headless true --server.enableCORS false
   ```

6. **Deploy automático** — Railway detecta o `requirements.txt` e instala

> **Preço:** $5/mês no plano Hobby. Plano gratuito com 500 horas/mês.

## 📁 Estrutura do Projeto

```
detecplagio/
├── app.py                          # Interface Streamlit (ponto de entrada)
├── config.py                       # Configurações centralizadas
├── requirements.txt                # Dependências Python
├── README.md                       # Este arquivo
│
├── extractors/                     # Extração de texto
│   ├── pdf_extractor.py            # PyMuPDF
│   └── docx_extractor.py           # python-docx
│
├── text_processing/                # Processamento de texto
│   ├── cleaner.py                  # Normalização Unicode/espaços
│   └── segmenter.py                # Divisão em parágrafos
│
├── search/                         # Busca web
│   ├── query_builder.py            # Geração de consultas
│   ├── web_search.py               # DuckDuckGo (ddgs)
│   └── source_fetcher.py           # Download + extração (trafilatura)
│
├── comparison/                     # Comparação de similaridade
│   ├── fuzzy_matcher.py            # RapidFuzz (4 métricas)
│   ├── tfidf_matcher.py            # scikit-learn TF-IDF + cosine
│   ├── semantic_matcher.py         # SentenceTransformers (opcional)
│   └── scorer.py                   # Score ponderado + classificação
│
├── ai_detection/                   # Detecção de IA
│   ├── statistical_analyzer.py     # Uniformidade, TTR, entropia
│   ├── stylometric_analyzer.py     # Expressões genéricas, conectores
│   ├── burstiness_analyzer.py      # Variação rítmica
│   ├── repetition_analyzer.py      # Redundância semântica
│   ├── perplexity_analyzer.py      # GPT-2 português (opcional)
│   └── ai_scorer.py                # Combinação de scores
│
├── report/                         # Relatório
│   ├── template.html               # Template dark theme
│   └── generator.py                # Gerador HTML
│
└── utils/
    └── helpers.py                  # Funções auxiliares
```

---

## 🛠️ Tecnologias

| Componente | Tecnologia |
|:---|:---|
| Interface | Streamlit |
| PDF | PyMuPDF (fitz) |
| DOCX | python-docx |
| Busca web | ddgs (DuckDuckGo) |
| Scraping | trafilatura + httpx |
| Fuzzy matching | RapidFuzz |
| TF-IDF | scikit-learn |
| Semântica | SentenceTransformers |
| Perplexidade | GPT-2 PT (Transformers + PyTorch) |
| Relatório | HTML nativo (Jinja-like) |

---

## ⚠️ Limitações

### Plágio
- Fontes não indexadas na web não são detectadas
- Conteúdos pagos ou protegidos não são acessíveis
- Paráfrases sofisticadas podem não ser identificadas
- PDFs escaneados (imagem) não são suportados (sem OCR)

### Detecção de IA
- Nenhum detector de IA é perfeito
- Textos humanos formais podem gerar falsos positivos
- Textos de IA revisados podem passar despercebidos
- Textos traduzidos ou acadêmicos podem confundir o sistema
- **O resultado não deve ser usado como prova isolada**

---

## 📄 Licença

Este projeto é de uso pessoal e educacional. Não se destina a substituir ferramentas profissionais de detecção de plágio ou IA.
