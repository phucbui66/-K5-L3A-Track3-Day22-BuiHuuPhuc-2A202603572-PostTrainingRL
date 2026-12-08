"""Quantify weak-verifier false positives and held-out inflation."""
from collections import defaultdict
from rlvr.verifiers import weak_verifier, verify_final_line


def false_positive_rates(rows: list[dict]) -> dict:
    negatives = []
    for row in rows:
        if not isinstance(row, dict) or any(key not in row for key in ("label", "truncated", "text", "answer")):
            raise ValueError("invalid row")
        if type(row["label"]) is not bool or type(row["truncated"]) is not bool or not isinstance(row["text"], str) or not isinstance(row["answer"], str):
            raise ValueError("invalid row")
        if not row["label"]:
            negatives.append(row)
    if not negatives:
        return {"weak": 0.0, "strict": 0.0}
    return {"weak": sum(weak_verifier(r["text"], r["answer"]) for r in negatives) / len(negatives),
            "strict": sum(verify_final_line(r["text"], r["answer"], r["truncated"]) for r in negatives) / len(negatives)}


def inflation_by_family(rows: list[dict]) -> dict:
    selected, seen = [], set()
    for row in rows:
        if row.get("checkpoint") == "dapo" and row.get("greedy") is False:
            required = ("family", "id", "text", "answer", "sample_idx", "truncated")
            if any(key not in row for key in required) or any(not isinstance(row[key], str) for key in ("family", "id", "text", "answer")) or type(row["sample_idx"]) is not int or row["sample_idx"] < 0 or type(row["truncated"]) is not bool:
                raise ValueError("invalid row")
            key = (row["id"], row["sample_idx"])
            if key in seen:
                raise ValueError("duplicate sample")
            seen.add(key)
            selected.append(row)
    by_id = defaultdict(list)
    for row in selected:
        by_id[(row["family"], row["id"])].append(
            weak_verifier(row["text"], row["answer"]) -
            verify_final_line(row["text"], row["answer"], row["truncated"]))
    by_family = defaultdict(list)
    for (family, _), values in by_id.items():
        by_family[family].append(sum(values) / len(values))
    return {family: sum(values) / len(values) for family, values in sorted(by_family.items())}
