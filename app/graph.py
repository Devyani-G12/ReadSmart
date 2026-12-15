import json
import re
import networkx as nx
from . import config

NP = r"[A-Za-z][\w\-/]*(?:\s[A-Za-z][\w\-/]*){0,3}"
PATTERNS = [
    (re.compile(rf"({NP})\s+(?:uses|utilizes|employs|leverages)\s+({NP})", re.I), "uses"),
    (re.compile(rf"({NP})\s+(?:is|are)\s+based on\s+({NP})", re.I), "based on"),
    (re.compile(rf"({NP})\s+(?:improves|outperforms|surpasses)\s+({NP})", re.I), "improves on"),
    (re.compile(rf"({NP})\s+(?:consists of|is composed of|comprises|includes|contains)\s+({NP})", re.I), "consists of"),
    (re.compile(rf"({NP})\s+(?:enables|allows|supports)\s+({NP})", re.I), "enables"),
    (re.compile(rf"({NP})\s+(?:is|are)\s+(?:a|an)\s+({NP})", re.I), "is a"),
]
CUT = {"to", "for", "and", "or", "that", "which", "in", "on", "with", "by", "from", "as", "is", "are",
       "of", "while", "when", "where", "but", "can", "also", "both", "than", "so"}
DET = {"the", "a", "an", "our", "this", "these", "that", "its", "their", "such", "each", "both", "all", "any"}
PRONOUNS = {"we", "it", "they", "this", "which", "he", "she", "i", "you", "there", "these", "those"}


def short(s, n=38):
    s = " ".join(str(s).split())
    return s if len(s) <= n else s[:n].rsplit(" ", 1)[0] + "…"


def clean_np(text, side):
    toks = text.split()
    cut = [i for i, t in enumerate(toks) if t.lower() in CUT]
    if cut:
        toks = toks[cut[-1] + 1:] if side == "s" else toks[:cut[0]]
    while toks and toks[0].lower() in DET:
        toks = toks[1:]
    if not toks or len(toks) > 4 or toks[0].lower() in PRONOUNS:
        return None
    return " ".join(toks).lower()


class KnowledgeGraph:
    def __init__(self):
        self.g = nx.MultiDiGraph()

    def _node(self, n, kind="concept"):
        if n not in self.g:
            self.g.add_node(n, kind=kind)
        elif kind != "concept":
            self.g.nodes[n]["kind"] = kind

    def _add(self, s, r, o, doc, page, sk="concept", ok="concept"):
        self._node(s, sk)
        self._node(o, ok)
        for d in (self.g.get_edge_data(s, o) or {}).values():
            if d["relation"] == r and d["doc"] == doc:
                return
        self.g.add_edge(s, o, relation=r, doc=doc, page=page)

    def add_profile(self, p):
        doc = p["doc"]
        paper = "paper: " + short(p["title"].split(":")[0], 30).lower()
        method = (p.get("method_name") or "proposed method").lower()
        self._add(paper, "proposes", method, doc, 1, "paper", "method")
        for b in p.get("based_on", []):
            self._add(paper, "based on", b.get("phrase", b["text"]).lower(), doc, b["page"], "paper", "concept")
        for d in p.get("datasets", []):
            self._add(method, "evaluated on", d.lower(), doc, 1, "method", "dataset")
        for m in p.get("metrics", []):
            self._add(method, "measured by", m.lower(), doc, 1, "method", "metric")
        for t in [k for k in p.get("key_terms", []) if k.lower() != method][:5]:
            self._add(paper, "focuses on", t.lower(), doc, 1, "paper", "concept")
        for c in p.get("concepts", []):
            self._add(c["s"], c["r"], c["o"], doc, c["page"])

    def add_chunks(self, chunks, salient=()):
        sal = [s.lower() for s in salient if s]
        for c in chunks:
            n = 0
            for sent in re.split(r"(?<=[.!?])\s+", c["text"]):
                for rx, rel in PATTERNS:
                    for m in rx.finditer(sent):
                        s, o = clean_np(m.group(1), "s"), clean_np(m.group(2), "o")
                        if not s or not o or s == o:
                            continue
                        if sal and not any(x in s or x in o or s in x or o in x for x in sal):
                            continue
                        self._add(s, rel, o, c["doc"], c["page"])
                        n += 1
                if n >= 6:
                    break

    def remove_doc(self, doc):
        drop = [(u, v, k) for u, v, k, d in self.g.edges(keys=True, data=True) if d["doc"] == doc]
        self.g.remove_edges_from(drop)
        self.g.remove_nodes_from([n for n in list(self.g) if self.g.degree(n) == 0])

    def facts(self, question, chunk_texts, limit=8):
        haystack = (question + " " + " ".join(chunk_texts)).lower()
        seeds = [n for n in self.g.nodes
                 if len(n) > 2 and re.search(rf"\b{re.escape(n)}\b", haystack)]
        seeds.sort(key=lambda n: self.g.degree(n), reverse=True)
        found = []
        for n in seeds[:5]:
            for u, v, d in list(self.g.out_edges(n, data=True)) + list(self.g.in_edges(n, data=True)):
                f = {"subject": u, "relation": d["relation"], "object": v, "doc": d["doc"], "page": d["page"]}
                if f not in found:
                    found.append(f)
        return found[:limit]

    def stats(self):
        return {"nodes": self.g.number_of_nodes(), "edges": self.g.number_of_edges()}

    def save(self):
        edges = [{"s": u, "o": v, **d} for u, v, d in self.g.edges(data=True)]
        kinds = {n: a.get("kind", "concept") for n, a in self.g.nodes(data=True)}
        config.GRAPH_FILE.write_text(json.dumps({"edges": edges, "kinds": kinds}))

    @classmethod
    def load(cls):
        kg = cls()
        if config.GRAPH_FILE.exists():
            data = json.loads(config.GRAPH_FILE.read_text())
            if isinstance(data, list):          # old format, no node kinds
                data = {"edges": data, "kinds": {}}
            for n, k in data["kinds"].items():
                kg.g.add_node(n, kind=k)
            for e in data["edges"]:
                kg.g.add_edge(e["s"], e["o"], relation=e["relation"], doc=e["doc"], page=e["page"])
        return kg