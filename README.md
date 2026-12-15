# ResearchGraph AI

This is my project for an explainable research assistant. You upload research papers
as PDFs, ask a question, and it answers using only those papers. Every answer shows
which document and page it came from, and if the papers don't have enough information
it says so instead of making something up.

I built it to learn about RAG, knowledge graphs and how to make AI answers more
trustworthy.

## How it works

```
PDF -> pages -> chunks -> embeddings -> ChromaDB
                  |
                  +-> concepts and relations -> knowledge graph (NetworkX)

question -> retrieve -> add graph facts -> draft answer -> check it -> answer + citations
                                                              |
                                                              +-> refuse if not supported
```

1. The PDF is split into small overlapping chunks and I keep the page number for each.
2. Each chunk is turned into an embedding and stored in ChromaDB.
3. At the same time, concepts and the links between them are pulled out and saved
   as a graph.
4. When you ask a question, the agent finds the closest chunks, adds related facts
   from the graph, and writes a draft answer. The agent is built with LangGraph.
5. The last step checks the draft. Each sentence is compared to the retrieved text.
   If too few sentences are backed up by the sources, the app refuses to answer.

The confidence score is half the best retrieval similarity and half the share of
sentences that were supported. The cutoff values are in `app/config.py`.

## Setup

You need Python 3.10 to 3.12.

```bash
python -m venv .rg_env
```

Activate it:

- Windows: `.rg_env\Scripts\Activate.ps1`
- Mac/Linux: `source .rg_env/bin/activate`

Then install and run:

```bash
pip install -r requirements.txt
cp .env.example .env
streamlit run ui.py
```

On Windows use `copy` instead of `cp`. The first run takes a bit longer because the
embedding model has to download.

`.env` is where you can put an OpenAI key (`OPENAI_API_KEY`). It's optional. Without
a key the app still works, but it just returns the most relevant sentences from the
papers instead of writing a full answer, and the graph is built from words that show
up together in a sentence.

There is also a REST API if you want to test it without the UI:

```bash
uvicorn app.api:app --reload
```

Endpoints: `/upload`, `/ask`, `/documents`, `/graph`. Docs are at
http://localhost:8000/docs.

## Evaluation

Put questions about your own papers in `eval/questions.json`. Add some that the papers
can't answer, to test the refusal. Then run:

```bash
python -m app.evaluate eval/questions.json
```

It prints four numbers:

- **hit@5**: how often a correct passage is in the top 5 results
- **MRR**: how high the first correct passage ranks
- **answer accuracy**: how often answerable questions got a correct answer
- **abstention accuracy**: how often unanswerable questions were refused

I changed the thresholds in `config.py` after looking at these numbers.

## Files

| File | What it does |
|---|---|
| `app/ingest.py` | reads PDFs and makes chunks |
| `app/store.py` | embeddings and search in ChromaDB |
| `app/graph.py` | builds the knowledge graph |
| `app/agent.py` | the LangGraph agent |
| `app/evaluate.py` | evaluation script |
| `app/api.py` | FastAPI backend |
| `ui.py` | Streamlit interface |

## Limitations

- Only works with PDFs that have real text. Scanned PDFs need OCR, which I didn't add.
- Without an LLM key, the graph is pretty rough and answers are just extracted sentences.
- The graph is stored in NetworkX and saved as a JSON file. Neo4j would be better for
  a bigger project.
- The thresholds were tuned on a small set of papers, so they may need changing.

## Ideas for later

- Add Neo4j for the graph
- OCR for scanned papers
- Show the graph with clickable nodes
- Try RAGAS for the evaluation