# Agentic RAG Course Planner

Agentic RAG system for university course planning using LangChain + FAISS.

## Architecture

- **Ingestion:** load PDF/HTML from `data/` and optional URL collection via `ingestion/collect_catalog_data.py`
- **Chunking:** `chunk_size=500`, `chunk_overlap=100`
- **Embeddings + FAISS:** OpenAI embeddings + local FAISS index in `vectorstore/index`
- **Generation:** structured response format:
  - `Answer:`
  - `Why:`
  - `Citations:`
  - `Clarifying questions:`
  - `Assumptions:`
- **Agents:** single-agent pipeline and 4-agent workflow (Intake, Retriever, Planner, Verifier)
- **Evaluation:** 25-query benchmark in `evaluation/evaluate.py`

## Tech Stack

- Python 3.10+
- LangChain, OpenAI, FAISS
- `pypdf`, `beautifulsoup4`
- Streamlit

## Project Structure

```text
.
├── data/
├── ingestion/
├── vectorstore/
├── agents/
├── prompts/
├── evaluation/
├── app/
├── build_index.py
├── main.py
├── requirements.txt
└── README.md
```

## Setup

```bash
python -m venv .venv
pip install -r requirements.txt
```

Set API key:

- PowerShell: `$env:OPENAI_API_KEY="your_openai_key"`
- macOS/Linux: `export OPENAI_API_KEY="your_openai_key"`

## Data Collection

### Manual
- Add `.pdf`, `.html`, `.htm` files into `data/`.

### URL-based
1. Add seed URLs in `data/catalog_sources.txt`
2. Run:

```bash
python ingestion/collect_catalog_data.py
```

### Auto crawl internal catalog links

```bash
python ingestion/collect_catalog_data.py --crawl --crawl-depth 2 --crawl-max-pages 80
```

## Run

### 1) Build index

```bash
python build_index.py
```

### 2) Single-agent CLI

```bash
python main.py --query "Create a 12-week AI engineer learning plan." --k 5
```

### 3) Multi-agent CLI

```bash
python main.py --mode crew --query "Build me a 10-week ML roadmap." --k 5 --student-info-json "{\"goal\":\"ML engineer\",\"current_level\":\"beginner\",\"time_per_week_hours\":\"8\",\"timeline_weeks\":\"10\",\"constraints\":\"budget-friendly\"}"
```

### 4) Streamlit app

```bash
streamlit run app/streamlit_app.py
```

### 5) Evaluation

```bash
python evaluation/evaluate.py
```

Result file: `evaluation/results.txt`

## Evaluation Metrics

- Citation coverage
- Prerequisite eligibility correctness
- Abstention accuracy

## Example Queries

- `Create a 12-week roadmap to become an ML engineer.`
- `Am I eligible for Deep Learning if I completed Python but not Linear Algebra?`
- `Suggest a semester plan for NLP-focused roles with 8 hours/week.`
- `Who won the FIFA World Cup in 2010?` (out-of-scope test)

## Troubleshooting

- Build index before querying: `python build_index.py`
- Ensure `OPENAI_API_KEY` is set
- Ensure `data/` contains source documents

