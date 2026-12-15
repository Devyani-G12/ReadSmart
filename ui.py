import streamlit as st
import json
import pandas as pd
from app import audit, diagrams, llm
from app.ingest import IngestError
from app.profile import md_escape as esc
from app.workspace import Workspace

st.set_page_config(page_title="ReadSmart AI",   page_icon="📚", layout="wide")


@st.cache_resource
def get_ws():
    return Workspace()


def set_q(text):
    st.session_state["q"] = text


def bullets(items):
    for it in items:
        st.markdown(f"- {esc(it['text'])} (p.{it['page']})")


ws = get_ws()
docs = ws.documents()

st.title("ResearchGraph AI")
st.caption("Ask questions across your papers. Every answer is cited, scored, and withheld if the evidence is weak.")

with st.sidebar:
    st.header("Documents")
    files = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)
    if files and st.button("Index documents"):
        for f in files:
            with st.spinner(f"Indexing {f.name}"):
                try:
                    n = ws.add_pdf(f.name, f.getvalue())
                    st.success(f"{f.name}: {n} chunks")
                except IngestError as e:
                    st.error(f"{f.name}: {e}")
        docs = ws.documents()
    for name, n in docs.items():
        st.text(f"- {name} ({n} chunks)")
    if docs:
        gone = st.selectbox("Remove a document", [""] + list(docs))
        if gone and st.button("Remove"):
            ws.delete(gone)
            st.rerun()
    st.divider()
    stats = ws.kg.stats()
    st.metric("Graph nodes", stats["nodes"])
    st.metric("Graph edges", stats["edges"])
    st.caption("Mode: " + ("LLM" if llm.available() else "extractive (no API key)"))

ask_tab, paper_tab, diagram_tab, history_tab = st.tabs(["Ask", "Paper overview", "Diagrams", "History"])

with ask_tab:
    if docs:
        ideas = ["Summarize this paper", "What is the method and workflow?",
                 "What are the key features?", "What is it based on? Show the references"]
        for col, idea in zip(st.columns(len(ideas)), ideas):
            col.button(idea, on_click=set_q, args=(idea,), use_container_width=True)
    q = st.text_input("Question", key="q")
    if q:
        with st.spinner("Researching"):
            r = ws.ask(q)
        if r["abstain"]:
            st.warning(r["answer"])
            if r.get("reason"):
                st.caption(r["reason"])
        else:
            st.markdown(r["answer"])
        c1, c2, c3 = st.columns(3)
        c1.metric("Confidence", f"{r.get('confidence', 0):.0%}")
        c2.metric("Claims supported", f"{r.get('support', 0):.0%}")
        c3.metric("Answered by", r.get("route", "-"))

        for title, dot in r.get("figures", []):
            st.subheader(title)
            st.graphviz_chart(dot)
        for c in r["citations"]:
            with st.expander(f"[{c['n']}] {c['doc']}, page {c['page']}"):
                st.text(c["snippet"] + "...")
        if r.get("facts"):
            with st.expander("Related facts from the knowledge graph"):
                for f in r["facts"]:
                    st.text(f"{f['subject']} -> {f['relation']} -> {f['object']}  ({f['doc']}, p.{f['page']})")

with paper_tab:
    profiles = ws.profiles()
    if not profiles:
        st.info("Upload and index a paper to see its overview.")
    else:
        name = st.selectbox("Paper", list(profiles), key="ov_doc")
        p = profiles[name]
        st.subheader(esc(p["title"]))
        st.caption(f"{p['pages']} pages. Profile built by: {p['mode']}"
                   + (f" (LLM unavailable: {p['llm_error']})" if p.get("llm_error") else ""))
        st.markdown("**Summary**")
        bullets(p["summary"])
        if p.get("problem"):
            st.markdown("**Problem it addresses**")
            bullets([p["problem"]])
        if p["contributions"] or p["features"]:
            st.markdown("**Key features and contributions**")
            bullets(p["contributions"] + p["features"])
        if p["steps"]:
            st.markdown(f"**Method workflow**" + (f" ({esc(p['method_name'])})" if p.get("method_name") else ""))
            bullets(p["steps"])
        if p["based_on"]:
            st.markdown("**Based on**")
            bullets(p["based_on"])
        if p["results"]:
            st.markdown("**Main results**")
            bullets(p["results"])
        st.markdown("**Datasets:** " + (esc(", ".join(p["datasets"])) or "none found"))
        st.markdown("**Metrics:** " + (esc(", ".join(p["metrics"])) or "none found"))
        st.markdown("**Key terms:** " + esc(", ".join(p["key_terms"])))
        r = p["references"]
        st.markdown(f"**References:** {r['count']} entries, {r['in_text']} in-text citations")
        if r["entries"]:
            with st.expander("Reference list (first entries)"):
                for e in r["entries"]:
                    st.text(e)
        with st.expander("Detected sections"):
            st.text(", ".join(f"{s['name']} (p.{s['page']})" for s in p["sections"]) or "none detected")

with diagram_tab:
    profiles = ws.profiles()
    if not profiles:
        st.info("Upload and index a paper to generate diagrams.")
    else:
        c1, c2 = st.columns(2)
        name = c1.selectbox("Paper", list(profiles), key="dg_doc")
        kind = c2.radio("Diagram", ["Concept map", "Workflow", "UML overview"], horizontal=True)
        p = profiles[name]
        if kind == "Concept map":
            dot = diagrams.concept_map(ws.kg, doc=name)
            note = "No relationships were extracted from this paper."
        elif kind == "Workflow":
            dot = diagrams.workflow(p)
            note = "No method steps were detected. An OpenAI key gives much better workflow extraction."
        else:
            dot = diagrams.uml(p)
            note = ""
        if dot:
            st.graphviz_chart(dot)
            with st.expander("Diagram source (paste into any Graphviz viewer)"):
                st.code(dot, language="dot")
        else:
            st.info(note)

with history_tab:
    st.caption("Audit log of every upload, rejection, deletion and question. Entries are hash-chained, "
               "so editing or removing an old entry is detectable.")
    records = audit.read(1000)
    ok, bad = audit.verify()
    if ok:
        st.success(f"Log integrity verified ({len(records)} recent entries shown)")
    else:
        st.error(f"Log has been altered or corrupted near line {bad}")
    if not records:
        st.info("Nothing recorded yet.")
    else:
        kinds = sorted({r["event"] for r in records})
        chosen = st.multiselect("Show events", kinds, default=kinds)
        rows = []
        for r in records:
            if r["event"] not in chosen:
                continue
            what = r.get("document") or r.get("question") or ""
            if r["event"] == "upload":
                detail = f"{r['pages']} pages, {r['chunks']} chunks, profile: {r['profile_mode']}, {r['ms']} ms"
            elif r["event"] == "upload_rejected":
                detail = r["reason"]
            elif r["event"] == "question":
                detail = (f"{'abstained' if r['abstained'] else 'answered'} via {r['route']}, "
                          f"confidence {r['confidence']:.0%}, sources: {', '.join(r['sources']) or 'none'}")
            else:
                detail = r.get("error", "")
            rows.append({"time (UTC)": r["time"].replace("T", " "), "event": r["event"], "item": what,
                         "details": detail, "source": r.get("source", "")})
        df = pd.DataFrame(rows)
        st.dataframe(df, use_container_width=True, hide_index=True)
        c1, c2 = st.columns(2)
        c1.download_button("Download CSV", df.to_csv(index=False), "audit_log.csv", "text/csv")
        c2.download_button("Download full JSON", json.dumps(records, indent=1), "audit_log.json", "application/json")
