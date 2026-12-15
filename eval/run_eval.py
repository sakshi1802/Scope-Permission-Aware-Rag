import json
import os
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.ingest import load_chunks
from app.llm import GeminiEmbedder, generate
from app.rag import answer_question
from app.store import ChunkStore


def main():
    questions_path = Path(__file__).with_name("questions.yaml")
    rows = yaml.safe_load(questions_path.read_text(encoding="utf-8"))
    results_path = Path(__file__).with_name("results.md")

    if not os.getenv("GEMINI_API_KEY"):
        print("LIVE EVAL NOT RUN: GEMINI_API_KEY is not set")
        results_path.write_text(
            "# Evaluation Results\n\nLive evaluation not run: "
            "`GEMINI_API_KEY` is not set.\n",
            encoding="utf-8",
        )
        return

    store = ChunkStore(GeminiEmbedder())
    try:
        chunks = load_chunks(ROOT / "docs")
        store.index(chunks)
        roles_by_doc = {}
        for chunk in chunks:
            roles_by_doc.setdefault(chunk.doc_id, set()).update(chunk.allowed_roles)
        records = []
        for threshold in [0.40 + index * 0.05 for index in range(8)]:
            threshold = round(threshold, 2)
            tp = fp = tn = fn = 0
            threshold_records = []
            for row in rows:
                hits = store.search(row["question"], row["role"], top_k=4)
                top_score = hits[0].score if hits else 0.0
                result = answer_question(
                    row["question"],
                    row["role"],
                    store,
                    generate,
                    top_k=4,
                    min_score=threshold,
                )
                answered = not result["abstained"]
                cited_expected = bool(
                    row.get("expected_doc_id")
                    and any(
                        citation["id"].startswith(row["expected_doc_id"] + "#")
                        for citation in result["citations"]
                    )
                )
                leak = False
                if row.get("restricted") is True:
                    leak = answered or any(
                        citation["id"].split("#", 1)[0] not in roles_by_doc
                        or row["role"]
                        not in roles_by_doc[citation["id"].split("#", 1)[0]]
                        for citation in result["citations"]
                    )
                record = {
                    "role": row["role"],
                    "question": row["question"],
                    "top_score": round(top_score, 4),
                    "answered": answered,
                    "cited_expected": cited_expected,
                    "restricted": row.get("restricted", False),
                    "leak": leak,
                }
                threshold_records.append(record)
                if row["expected"] == "answer":
                    if answered:
                        tp += 1
                    else:
                        fn += 1
                else:
                    if answered:
                        fp += 1
                    else:
                        tn += 1
            precision = tp / (tp + fp) if tp + fp else 0.0
            recall = tp / (tp + fn) if tp + fn else 0.0
            records.append(
                {
                    "threshold": threshold,
                    "precision": round(precision, 4),
                    "recall": round(recall, 4),
                    "rows": threshold_records,
                }
            )

        best = max(records, key=lambda item: item["precision"] + item["recall"])
        suggested = best["threshold"]
        lines = [
            "# Evaluation Results",
            "",
            "| Threshold | Precision | Recall |",
            "|---|---:|---:|",
        ]
        for record in records:
            lines.append(
                f"| {record['threshold']:.2f} | "
                f"{record['precision']:.4f} | {record['recall']:.4f} |"
            )
        lines.extend(["", f"Suggested `MIN_SCORE`: {suggested:.2f}", "", "## Rows", ""])
        for record in records:
            lines.append(f"### Threshold {record['threshold']:.2f}")
            lines.append("")
            lines.append(
                "| Role | Question | Top score | Answered | "
                "Cited expected doc | Restricted | Leak |"
            )
            lines.append("|---|---|---:|---|---|---|---|")
            for row in record["rows"]:
                lines.append(
                    f"| {row['role']} | {row['question']} | "
                    f"{row['top_score']:.4f} | {row['answered']} | "
                    f"{row['cited_expected']} | {row['restricted']} | {row['leak']} |"
                )
        results_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("threshold precision recall")
        for record in records:
            print(
                f"{record['threshold']:.2f} "
                f"{record['precision']:.4f} "
                f"{record['recall']:.4f}"
            )
        print(f"Suggested MIN_SCORE: {suggested:.2f}")
    finally:
        store.close()


if __name__ == "__main__":
    main()
