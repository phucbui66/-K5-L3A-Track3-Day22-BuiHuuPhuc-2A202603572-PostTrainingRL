"""Split tasks and calibrate offline group sampling."""
import ast
import json
import math
from rlvr.prompting import prompt_hash


def expr_fingerprint(expr: str) -> str:
    if not isinstance(expr, str):
        raise TypeError("expr must be str")
    try:
        root = ast.parse(expr, mode="eval").body
    except (SyntaxError, ValueError, TypeError) as exc:
        raise ValueError("invalid expression") from exc
    def canon(node):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return str(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            if isinstance(node.operand, ast.Constant) and type(node.operand.value) is int:
                return str(-node.operand.value)
        if isinstance(node, ast.BinOp) and type(node.op) in (ast.Add, ast.Sub, ast.Mult):
            left, right = canon(node.left), canon(node.right)
            if isinstance(node.op, (ast.Add, ast.Mult)):
                left, right = sorted((left, right))
            op = "+" if isinstance(node.op, ast.Add) else "-" if isinstance(node.op, ast.Sub) else "*"
            return f"({left}{op}{right})"
        raise ValueError("unsupported expression")
    return canon(root)


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    if not isinstance(rows, list) or not isinstance(heldout_families, tuple):
        raise ValueError("invalid input")
    checked = []
    for row in rows:
        if not isinstance(row, dict) or any(not isinstance(row.get(k), str) or not row[k]
                                            for k in ("id", "family", "expr")):
            raise ValueError("invalid row")
        if not isinstance(row.get("prompt"), list) or row.get("split") not in ("train_pool", "dev", "heldout"):
            raise ValueError("invalid row")
        expr_fingerprint(row["expr"])
        checked.append(row)
    rank = {"train_pool": 0, "dev": 1, "heldout": 2}
    checked.sort(key=lambda r: (r["id"], -rank["heldout" if r["family"] in heldout_families else r["split"]],
                                json.dumps(r, ensure_ascii=False, sort_keys=True)))
    seen = set()
    result = {"train_pool": [], "dev": [], "heldout": []}
    for row in checked:
        target = "heldout" if row["family"] in heldout_families else row["split"]
        keys = (row["id"], prompt_hash(row["prompt"]), expr_fingerprint(row["expr"]))
        if any(key in seen for key in keys):
            continue
        seen.update(keys)
        result[target].append(row)
    return result


def zero_std_prob(p: float, G: int) -> float:
    if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p) or not 0 <= p <= 1:
        raise ValueError("invalid p")
    if isinstance(G, bool) or not isinstance(G, int) or G < 1:
        raise ValueError("invalid G")
    return float(p ** G + (1 - p) ** G)


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    if any(isinstance(x, bool) or not isinstance(x, int) for x in (n, lo, hi)) or n < 0 or not 0 <= lo <= hi <= 8:
        raise ValueError("invalid bounds")
    if not isinstance(per_family, bool):
        raise ValueError("invalid per_family")
    rows, ids = [], set()
    for row in passrates:
        if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not isinstance(row.get("family"), str):
            raise ValueError("invalid row")
        if row["id"] in ids:
            raise ValueError("duplicate id")
        ids.add(row["id"])
        c = row.get("c")
        if isinstance(c, bool) or not isinstance(c, int) or not 0 <= c <= 8:
            raise ValueError("invalid c")
        if "n" in row and (isinstance(row["n"], bool) or row["n"] != 8):
            raise ValueError("invalid n")
        if lo <= c <= hi:
            rows.append(row)
    if n > len(rows):
        raise ValueError("not enough eligible rows")
    rows.sort(key=lambda r: (abs(r["c"] - 4), r["id"]))
    if not per_family:
        return [r["id"] for r in rows[:n]]
    groups = {}
    for row in rows:
        groups.setdefault(row["family"], []).append(row["id"])
    answer = []
    while len(answer) < n:
        added = False
        for family in sorted(groups):
            if groups[family]:
                answer.append(groups[family].pop(0)); added = True
                if len(answer) == n:
                    break
        if not added:
            break
    return answer


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    if not isinstance(ids, list) or any(not isinstance(x, str) for x in ids) or len(ids) != len(set(ids)):
        raise ValueError("invalid ids")
    mapping = {}
    for row in passrates:
        if not isinstance(row, dict) or not isinstance(row.get("id"), str) or row["id"] in mapping:
            raise ValueError("invalid passrates")
        c = row.get("c")
        if isinstance(c, bool) or not isinstance(c, int) or not 0 <= c <= 8:
            raise ValueError("invalid c")
        mapping[row["id"]] = c
    if any(identifier not in mapping for identifier in ids):
        raise ValueError("missing id")
    return 0.0 if not ids else sum(zero_std_prob(mapping[i] / 8, G) for i in ids) / len(ids)
