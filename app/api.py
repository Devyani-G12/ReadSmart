from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel
from .workspace import IngestError, Workspace

app = FastAPI(title="ResearchGraph AI")
ws = Workspace()


class Question(BaseModel):
    question: str


@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are supported")
    n = ws.add_pdf(file.filename, await file.read())
    return {"document": file.filename, "chunks": n}


@app.get("/documents")
def documents():
    return ws.documents()


@app.post("/ask")
def ask(q: Question):
    r = ws.ask(q.question, source="api")
    return {
        "answer": r["answer"],
        "abstained": r["abstain"],
        "confidence": round(r.get("confidence", 0), 3),
        "support": round(r.get("support", 0), 3),
        "citations": r["citations"],
        "graph_facts": r.get("facts", []),
        "route": r.get("route"),
        "reason": r.get("reason"),
    }


@app.get("/documents/{name}/profile")
def doc_profile(name: str):
    try:
        prof = ws.profile(name)
    except IngestError as e:
        raise HTTPException(400, str(e))
    if not prof:
        raise HTTPException(404, "Document not found")
    return prof



@app.get("/audit")
def audit_log(limit: int = 100):
    ok, bad = ws.audit.verify()
    return {"intact": ok, "first_bad_line": bad, "records": ws.audit.read(min(max(limit, 1), 1000))}


@app.get("/graph")
def graph():
    return ws.kg.stats()
