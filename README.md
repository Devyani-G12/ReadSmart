# ReadSmart – Explainable AI Research Assistant

**ReadSmart** is an AI-powered research assistant that helps users explore academic research papers through intelligent question answering. It combines Retrieval-Augmented Generation (RAG), Knowledge Graphs, and LangGraph to generate evidence-based answers with document-level and page-level citations.

Unlike conventional AI chatbots, ReadSmart answers questions using the uploaded research papers and refuses to generate answers when sufficient supporting evidence is unavailable.

## Key Features

- **PDF-Based Research:** Upload academic research papers and query their contents.
- **Retrieval-Augmented Generation (RAG):** Retrieves relevant passages using semantic similarity.
- **Knowledge Graph Integration:** Extracts concepts and relationships to enhance contextual understanding.
- **Explainable Answers:** Provides document references and page numbers for retrieved evidence.
- **Hallucination Prevention:** Checks generated answers against retrieved source passages.
- **Confidence Scoring:** Combines retrieval similarity and sentence-level evidence support.
- **Intelligent Refusal:** Abstains from answering when the available research does not sufficiently support a response.
- **Research Evaluation:** Evaluates retrieval performance, answer accuracy, and abstention accuracy.
- **REST API:** Provides endpoints for document uploads, queries, document listing, and graph access.

## System Architecture

```text
              RESEARCH PAPER (PDF)
                       |
                       v
                 PDF PROCESSING
                       |
                       v
                 TEXT EXTRACTION
                       |
                       v
                 CHUNKING
                       |
              +--------+--------+
              |                 |
              v                 v
         EMBEDDINGS       KNOWLEDGE GRAPH
              |                 |
              v                 v
           ChromaDB          NetworkX
              |                 |
              +--------+--------+
                       |
                       v
                USER QUESTION
                       |
                       v
               SEMANTIC RETRIEVAL
                       |
                       v
               GRAPH ENRICHMENT
                       |
                       v
                LANGGRAPH AGENT
                       |
                       v
               ANSWER VERIFICATION
                       |
              +--------+--------+
              |                 |
              v                 v
        SUPPORTED ANSWER    REFUSAL
              |
              v
       PAGE-LEVEL CITATIONS
```

## How It Works

1. **Document Ingestion:** Uploaded PDFs are processed, and text is extracted page by page.
2. **Text Chunking:** Extracted content is divided into overlapping chunks while preserving page metadata.
3. **Vector Embeddings:** Text chunks are converted into embeddings and stored in ChromaDB.
4. **Knowledge Graph Construction:** Concepts and relationships are extracted and represented using NetworkX.
5. **Question Retrieval:** Relevant passages are retrieved through semantic similarity search.
6. **Graph Enrichment:** Related graph information is added to the retrieved context.
7. **Answer Generation:** A LangGraph-based agent generates a response using the available evidence.
8. **Answer Verification:** Each generated sentence is checked against retrieved source passages.
9. **Evidence-Based Response:** The system provides a supported answer with citations or refuses when the evidence is insufficient.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| AI Architecture | Retrieval-Augmented Generation (RAG) |
| Agent Framework | LangGraph |
| Vector Database | ChromaDB |
| Knowledge Graph | NetworkX |
| Embeddings | Sentence Transformers |
| Backend API | FastAPI |
| Frontend | Streamlit |
| PDF Processing | PDF text extraction libraries |
| LLM Integration | OpenAI API (Optional) |

## Project Structure

```text
ReadSmart/
│
├── app/
│   ├── __init__.py
│   ├── agent.py
│   ├── api.py
│   ├── audit.py
│   ├── config.py
│   ├── diagrams.py
│   ├── evaluate.py
│   ├── graph.py
│   ├── ingest.py
│   ├── llm.py
│   ├── profile.py
│   ├── store.py
│   └── workspace.py
│
├── eval/
│   └── questions.json
│
├── requirements.txt
├── ui.py
├── README.md
└── .gitignore
```

## Installation and Usage

**Requirements**
- Python 3.10–3.12
- pip
- Git

**1. Clone the repository**

```bash
git clone https://github.com/Devyani-G12/ReadSmart.git
cd ReadSmart
```

**2. Install dependencies**

```bash
pip install -r requirements.txt
```

**3. Configure API credentials (Optional)**

Create a `.env` file in the project root and add your OpenAI API key:

```env
OPENAI_API_KEY=your_api_key_here
```

Never commit API keys or secret credentials to GitHub.

**4. Launch the application**

```bash
streamlit run ui.py
```

The application will be available through the local Streamlit URL displayed in the terminal.

## REST API

ReadSmart also provides a FastAPI backend.

Start the API server:

```bash
uvicorn app.api:app --reload
```

Interactive API documentation:

```text
http://localhost:8000/docs
```

### Available Endpoints

| Endpoint | Function |
|---|---|
| `/upload` | Upload research papers |
| `/ask` | Ask questions about uploaded papers |
| `/documents` | Retrieve uploaded document information |
| `/graph` | Access knowledge graph information |

## Evaluation

ReadSmart includes an evaluation module to measure retrieval quality, answer correctness, and refusal performance.

Add evaluation questions to:

```text
eval/questions.json
```

Run the evaluation:

```bash
python -m app.evaluate eval/questions.json
```

### Evaluation Metrics

| Metric | Description |
|---|---|
| Hit@5 | Measures whether a relevant passage appears in the top five retrieved results. |
| MRR | Measures the ranking position of the first relevant result. |
| Answer Accuracy | Measures correctness on answerable questions. |
| Abstention Accuracy | Measures whether unsupported questions are correctly refused. |

## Limitations

- Currently supports text-based PDFs; scanned documents require OCR.
- Knowledge graph extraction without an LLM relies on sentence-level word co-occurrence and is less semantically accurate.
- NetworkX is used for graph storage; Neo4j could support larger-scale graph operations.
- Confidence thresholds are configurable and require further evaluation on larger datasets.
- Evaluation results depend on the quality and coverage of the test questions.

## Future Enhancements

- Integrate Neo4j for scalable knowledge graph storage.
- Add OCR support for scanned research papers.
- Introduce interactive knowledge graph visualization.
- Integrate RAGAS for advanced RAG evaluation.
- Improve evidence verification and confidence calibration.
- Support larger research collections and multi-document reasoning.

## Project Objective

ReadSmart aims to make AI-assisted academic research more transparent, explainable, and trustworthy by ensuring that generated answers remain grounded in verifiable research evidence.

**Research smarter. Verify every answer.**
