import hashlib
import time
from . import audit, config, profile
from .agent import build_agent
from .graph import KnowledgeGraph
from .ingest import IngestError, check_pdf, chunk_pages, read_pdf, safe_name
from .store import VectorStore


class Workspace:
    def __init__(self):
        self.store = VectorStore()
        self.kg = KnowledgeGraph.load()
        self.agent = build_agent(self.store, self.kg)

    def add_pdf(self, name, data, source="ui"):
        t0 = time.perf_counter()
        try:
            clean = safe_name(name)
            check_pdf(data)
            path = config.UPLOADS / clean
            path.write_bytes(data)
            try:
                pages = read_pdf(path)
            except IngestError:
                path.unlink(missing_ok=True)
                raise
        except IngestError as e:
            audit.log("upload_rejected", document=str(name)[:100], reason=str(e), size_kb=len(data) // 1024,
                      source=source)
            raise
        prof = profile.build_profile(clean, pages)
        profile.save(prof)
        chunks = chunk_pages(clean, pages)
        self.store.add(chunks)
        self.kg.remove_doc(clean)          # re-upload replaces old edges
        self.kg.add_profile(prof)
        self.kg.add_chunks(chunks, salient=prof["key_terms"] + [prof.get("method_name") or ""])
        self.kg.save()
        audit.log("upload", document=clean, size_kb=len(data) // 1024, sha256=hashlib.sha256(data).hexdigest()[:16],
                  pages=len(pages), chunks=len(chunks), profile_mode=prof["mode"],
                  llm_error=prof.get("llm_error"), graph=self.kg.stats(),
                  ms=int((time.perf_counter() - t0) * 1000), source=source)
        return len(chunks)

    def delete(self, name, source="ui"):
        name = safe_name(name)
        self.store.remove(name)
        self.kg.remove_doc(name)
        self.kg.save()
        profile.remove(name)
        (config.UPLOADS / name).unlink(missing_ok=True)
        audit.log("delete", document=name, source=source)

    def ask(self, question, source="ui"):
        t0 = time.perf_counter()
        try:
            r = self.agent.invoke({"question": question})
        except Exception as e:
            audit.log("error", question=question if config.LOG_QUESTIONS else "[hidden]",
                      error=f"{type(e).__name__}: {e}", source=source)
            raise
        audit.log("question",
                  question=question if config.LOG_QUESTIONS else "[hidden]",
                  route=r.get("route"), abstained=r["abstain"], reason=r.get("reason"),
                  confidence=round(r.get("confidence", 0), 3), support=round(r.get("support", 0), 3),
                  sources=[f"{c['doc']} p.{c['page']}" for c in r["citations"]],
                  answer_preview=r["answer"][:300] if config.LOG_QUESTIONS else "[hidden]",
                  ms=int((time.perf_counter() - t0) * 1000), source=source)
        return r

    def documents(self):
        return self.store.documents()

    def profiles(self):
        return profile.load_all()

    def profile(self, name):
        return profile.load(safe_name(name))