"""Pass-at-k and paired, family-stratified intervals."""
import math
import random
from collections import defaultdict


def pass_at_k(n: int, c: int, k: int) -> float:
    if any(isinstance(x, bool) or not isinstance(x, int) for x in (n, c, k)) or n < 1 or c < 0 or c > n or k < 1 or k > n:
        raise ValueError("invalid arguments")
    if n - c < k:
        return 1.0
    probability = 1.0
    for i in range(k):
        probability *= (n - c - i) / (n - i)
    return 1.0 - probability


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    if not isinstance(a, dict) or set(a) != set(b) or set(a) != set(families) or not a:
        raise ValueError("invalid keys")
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in a.values()) or any(not isinstance(v, str) for v in families.values()):
        raise ValueError("invalid values")
    if isinstance(iters, bool) or not isinstance(iters, int) or iters <= 0 or isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("invalid bootstrap args")
    delta = {key: a[key] - b[key] for key in a}
    groups = defaultdict(list)
    for key in sorted(delta):
        groups[families[key]].append(delta[key])
    original = sum(delta.values()) / len(delta)
    rng = random.Random(seed)
    samples = []
    for _ in range(iters):
        chosen = []
        for family in sorted(groups):
            values = groups[family]
            chosen.extend(values[rng.randrange(len(values))] for _ in values)
        samples.append(sum(chosen) / len(chosen))
    samples.sort()
    lo = samples[math.ceil(0.025 * iters) - 1]
    hi = samples[math.ceil(0.975 * iters) - 1]
    return original, lo, hi


def _validate_row(row):
    required = ("checkpoint", "family", "id", "sample_idx", "greedy", "formatted", "truncated", "correct", "length")
    if not isinstance(row, dict) or any(key not in row for key in required):
        raise ValueError("invalid row")
    if any(not isinstance(row[key], str) or not row[key] for key in ("checkpoint", "family", "id")):
        raise ValueError("invalid string")
    if isinstance(row["sample_idx"], bool) or not isinstance(row["sample_idx"], int) or row["sample_idx"] < 0:
        raise ValueError("invalid sample_idx")
    if any(type(row[key]) is not bool for key in ("greedy", "formatted", "truncated")) or row["correct"] not in (0, 1) or isinstance(row["correct"], bool) or isinstance(row["length"], bool) or not isinstance(row["length"], int) or row["length"] < 0:
        raise ValueError("invalid row values")


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    if not isinstance(k_list, (list, tuple)) or any(isinstance(k, bool) or not isinstance(k, int) or k <= 0 for k in k_list) or len(set(k_list)) != len(k_list):
        raise ValueError("invalid k_list")
    if not rows:
        return {}
    for row in rows:
        _validate_row(row)
    pairs = defaultdict(list)
    seen = set()
    for row in rows:
        key = (row["checkpoint"], row["id"])
        if (key, row["sample_idx"]) in seen:
            raise ValueError("duplicate sample")
        seen.add((key, row["sample_idx"]))
        pairs[key].append(row)
    for key, values in pairs.items():
        greedy = [r for r in values if r["greedy"]]
        normal = [r for r in values if not r["greedy"]]
        if len(greedy) != 1 or not normal or any(k > len(normal) for k in k_list):
            raise ValueError("invalid samples")
    result = {}
    for checkpoint in sorted({r["checkpoint"] for r in rows}):
        cp_rows = [r for r in rows if r["checkpoint"] == checkpoint]
        def calc(subset):
            ids = defaultdict(list)
            for r in subset:
                if not r["greedy"]:
                    ids[r["id"]].append(r["correct"])
            out = {f"pass_at_{k}": sum(pass_at_k(len(v), sum(v), k) for v in ids.values()) / len(ids) for k in k_list}
            greedy = [r["correct"] for r in subset if r["greedy"]]
            out.update(greedy_accuracy=sum(greedy) / len(greedy),
                       format_rate=sum(r["formatted"] for r in subset) / len(subset),
                       truncation_rate=sum(r["truncated"] for r in subset) / len(subset),
                       mean_length=sum(r["length"] for r in subset) / len(subset))
            return out
        result[checkpoint] = calc(cp_rows)
        result[checkpoint]["by_family"] = {family: calc([r for r in cp_rows if r["family"] == family])
                                           for family in sorted({r["family"] for r in cp_rows})}
    return result
