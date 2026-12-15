import json
import sys
from pathlib import Path
from . import config
from .workspace import Workspace


def contains(text, keywords):
    t = text.lower()
    return any(k.lower() in t for k in keywords)


def run(path):
    ws = Workspace()
    items = json.loads(Path(path).read_text())
    rows = []
    for it in items:
        hits = ws.store.search(it["question"], k=config.TOP_K)
        rank = next((i + 1 for i, h in enumerate(hits)
                     if contains(h["text"], it["keywords"]) and it.get("doc", h["doc"]) == h["doc"]), None)
        res = ws.ask(it["question"])
        if it["answerable"]:
            correct = (not res["abstain"]) and contains(res["answer"], it["keywords"])
        else:
            correct = res["abstain"]
        rows.append({"question": it["question"], "answerable": it["answerable"], "rank": rank,
                     "correct": correct, "confidence": round(res.get("confidence", 0), 2)})

    ans = [r for r in rows if r["answerable"]]
    unans = [r for r in rows if not r["answerable"]]
    report = {
        "questions": len(rows),
        f"hit@{config.TOP_K}": round(sum(r["rank"] is not None for r in ans) / max(len(ans), 1), 3),
        "mrr": round(sum(1 / r["rank"] for r in ans if r["rank"]) / max(len(ans), 1), 3),
        "answer_accuracy": round(sum(r["correct"] for r in ans) / max(len(ans), 1), 3),
        "abstention_accuracy": round(sum(r["correct"] for r in unans) / max(len(unans), 1), 3),
    }
    out = Path(path).parent / "results.json"
    out.write_text(json.dumps({"summary": report, "rows": rows}, indent=2))
    for k, v in report.items():
        print(f"{k:22} {v}")
    print(f"details -> {out}")


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "eval/questions.json")
