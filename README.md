# Amit Ranjan — Cloud AI Portfolio Assistant

[Live portfolio](https://amitr2k11.github.io/amit/) · [API health](https://portfolio-chatbot-cloud.onrender.com/health) · [API documentation](https://portfolio-chatbot-cloud.onrender.com/docs)

## Product problem
Recruiters need quick, specific, factual answers about Amit's product management experience, achievements and case studies without reading every resume.

## Solution
A public chat widget calls a FastAPI backend. The backend retrieves relevant passages from `knowledge.txt` using FastEmbed embeddings and a small exact cosine-similarity index, with keyword fallback and employer-aware ranking, then supplies that context to Gemini. The assistant omits unsupported claims and redirects unanswered questions to Amit. Earlier prototypes used FAISS / Ollama; see [local version](https://github.com/amitr2k11/portfolio_chatbot_api).

```mermaid
flowchart LR
  A[Portfolio browser] --> B[FastAPI /chat]
  B --> C[Employer-aware semantic retrieval]
  C --> D[Public knowledge.txt]
  C --> E[Gemini]
  E --> B
  B --> A
```

## Run locally

```bash
git clone https://github.com/amitr2k11/portfolio-chatbot-cloud.git
cd portfolio-chatbot-cloud
python -m venv .venv
# activate the environment for your OS
pip install -r requirements.txt
# Set GEMINI_API_KEY securely in the environment or gitignored .env
uvicorn main:app --reload
```

Optional model override: `GEMINI_MODEL`. The default remains `gemini-3.5-flash-lite`. The first semantic request can take longer while FastEmbed initializes. The current corpus is indexed in memory directly from the source file; legacy binary artifacts are not loaded.

## API

| Method | Path | Purpose |
|---|---|---|
| GET | /health | Release, configured model and provider status (not a full provider readiness probe) |
| POST | /chat | JSON request: `{"question":"What was Amit's latest role?"}`; returns `{"answer":"..."}` |

## Deployment
Existing Render web service, connected to the GitHub main branch. Build: `pip install -r requirements.txt`; start: `uvicorn main:app --host 0.0.0.0 --port $PORT`. Set the Gemini key via Render environment variables, not repository files. Verify health and a real question from the portfolio after deployment.

## Verification
```bash
python -m unittest test_rag_search -v
```
Tests use keyword fallback without downloading a model. For semantic smoke testing run `python build_index.py` after installing dependencies. A full end-to-end test requires the Gemini key.

## Limitations
This is a portfolio demonstration, not an SLA-backed service. Model answers can still be imperfect. CORS and a three-request concurrency cap do not replace authentication or provider quotas; cold starts are possible. No claim of measured accuracy is made.
