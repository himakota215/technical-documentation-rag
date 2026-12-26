# Technical Documentation RAG

A retrieval-augmented assistant for asking questions about Python, Java, React,
and Spring Boot documentation. It retrieves passages from local HTML
documentation, reranks them, and uses the Groq API to generate cited answers.

## Requirements

- Python 3.11 or later
- A Groq API key for the chat app and RAGAS evaluation
- Internet access the first time documentation and machine-learning models are
  downloaded

## Setup

Run these commands from the project root in PowerShell:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Create a `.env` file in the project root. Keep it private and do not commit it:

```dotenv
GROQ_API_KEY=your_groq_api_key
# Optional
GROQ_MODEL=openai/gpt-oss-20b
# Optional RAGAS judge model
RAGAS_MODEL=openai/gpt-oss-120b
```

## Download and build the knowledge base

Run each command from the project root:

```powershell
python rag\download_docs.py
python rag\html_loader.py
python rag\chunking.py
python rag\embeddings.py
```

The downloader saves source HTML under `data/raw/` and records page URLs in
each technology's `manifest.json`. The remaining commands extract sections,
create chunks, and build the FAISS index under `vectorstore/`. The Python
documentation archive is downloaded from the official Python documentation
site; only its tutorial and library HTML pages are extracted.

## Run the app

```powershell
python -m streamlit run app\app.py
```

Choose a technology in the sidebar, enter a question, and follow the cited
source links in the answer.

## Evaluation

Run retrieval metrics against `data/evaluation/questions.json`:

```powershell
python rag\evaluate.py
```

Pass `--no-filter` to evaluate without restricting retrieval to the question's
technology:

```powershell
python rag\evaluate.py --no-filter
```

RAGAS evaluation calls the Groq API and writes resumable results to
`data/evaluation/ragas_results.json`:

```powershell
python rag\ragas_eval.py
```

Pass a number to limit the number of questions in that run, for example
`python rag\ragas_eval.py 3`.

## Project layout

```text
app/                  Streamlit application
data/evaluation/      Evaluation questions and results
data/raw/             Downloaded source documentation
data/processed/       Extracted documents and generated chunks
rag/                  Download, ingestion, retrieval, and evaluation code
vectorstore/          Generated FAISS index and indexed chunks
```
