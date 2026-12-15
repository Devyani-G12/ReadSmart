import html
import textwrap
from .profile import shorten

COLORS = {
    "paper": ("#dbeafe", "#1d4ed8"), "method": ("#ffedd5", "#c2410c"), "dataset": ("#dcfce7", "#15803d"),
    "metric": ("#fef9c3", "#a16207"), "concept": ("#f3f4f6", "#6b7280"),
}
SHAPES = {"dataset": "cylinder", "metric": "note"}
HEAD = ('rankdir={d}; bgcolor="transparent"; nodesep=0.4; ranksep=0.5;\n'
        'node [fontname="Helvetica", fontsize=10, style="rounded,filled", shape=box];\n'
        'edge [fontname="Helvetica", fontsize=9, color="#6b7280", fontcolor="#6b7280"];')


def q(s):
    return str(s).replace("\\", "").replace('"', "'")


def wrap(s, w=26):
    return "\\n".join(textwrap.wrap(q(s), w)) or q(s)


def concept_map(kg, doc=None, max_edges=40):
    edges = [(u, v, d) for u, v, d in kg.g.edges(data=True) if doc is None or d["doc"] == doc]
    if not edges:
        return None
    edges.sort(key=lambda e: -(kg.g.degree(e[0]) + kg.g.degree(e[1])))
    lines = ["digraph G {", HEAD.format(d="LR")]
    seen = set()
    for u, v, d in edges[:max_edges]:
        for n in (u, v):
            if n not in seen:
                seen.add(n)
                kind = kg.g.nodes[n].get("kind", "concept")
                fill, line = COLORS.get(kind, COLORS["concept"])
                lines.append(f'"{q(n)}" [label="{wrap(n)}", fillcolor="{fill}", color="{line}", '
                             f'shape={SHAPES.get(kind, "box")}];')
        lines.append(f'"{q(u)}" -> "{q(v)}" [label="{q(d["relation"])}"];')
    lines.append("}")
    return "\n".join(lines)


def workflow(p):
    steps = p.get("steps") or []
    if not steps:
        return None
    lines = ["digraph W {", HEAD.format(d="TB"),
             'start [label="Input", shape=oval, fillcolor="#dbeafe", color="#1d4ed8"];']
    prev = "start"
    for i, s in enumerate(steps, 1):
        lines.append(f's{i} [label="{i}. {wrap(s["text"], 34)}\\n(p.{s["page"]})", '
                     f'fillcolor="#ffedd5", color="#c2410c"];')
        lines.append(f"{prev} -> s{i};")
        prev = f"s{i}"
    lines.append('end [label="Result", shape=oval, fillcolor="#dcfce7", color="#15803d"];')
    lines.append(f"{prev} -> end;\n}}")
    return "\n".join(lines)


def _cls(name, attrs=(), ops=(), stereotype=None, fill="#dbeafe"):
    def block(items):
        body = "<br/>".join(html.escape(textwrap.shorten(str(i), 44, placeholder="…")) for i in items) or " "
        return f'<tr><td align="left" balign="left">{body}</td></tr>'
    head = (f"&lt;&lt;{stereotype}&gt;&gt;<br/>" if stereotype else "") + f"<b>{html.escape(str(name))}</b>"
    return (f'<<table border="1" cellborder="0" cellspacing="0" cellpadding="5" color="#6b7280">'
            f'<tr><td bgcolor="{fill}">{head}</td></tr>{block(attrs)}'
            f'{block(ops) if ops else ""}</table>>')


def uml(p):
    refs = p.get("references", {})
    paper = _cls("Paper", [f"title: {p['title']}",
                           "field: " + ", ".join(p.get("key_terms", [])[:2]),
                           f"pages: {p.get('pages', '?')}",
                           f"references: {refs.get('count', 0)}"])
    method_name = p.get("method_name") or "ProposedMethod"
    ops = [f"{i}. {shorten(s['text'], 34)}" for i, s in enumerate(p.get("steps", [])[:6], 1)]
    lines = ["digraph U {", HEAD.format(d="LR").replace("shape=box", 'shape=plain, fillcolor="#ffffff"'),
             f"paper [label={paper}];",
             f"method [label={_cls(method_name, ['<<proposed>>'], ops, fill='#ffedd5')}];",
             'paper -> method [label="proposes", arrowhead=vee];']
    based = [b.get("phrase", b["text"]) for b in p.get("based_on", [])]
    if based:
        lines.append(f"base [label={_cls('BaseWork', based, stereotype='prior work', fill='#f3f4f6')}];")
        lines.append('paper -> base [label="based on", style=dashed, arrowhead=empty];')
    if p.get("datasets"):
        lines.append(f"data [label={_cls('Dataset', p['datasets'], stereotype='data', fill='#dcfce7')}];")
        lines.append('method -> data [label="evaluated on", style=dashed, arrowhead=vee];')
    if p.get("metrics"):
        lines.append(f"metric [label={_cls('Metric', p['metrics'], stereotype='measure', fill='#fef9c3')}];")
        lines.append('method -> metric [label="measured by", style=dashed, arrowhead=vee];')
    lines.append("}")
    return "\n".join(lines)
