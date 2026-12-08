"""Scalar exercises for grouped policy objectives."""
import math


def _std(values):
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    return math.sqrt(sum((x - mean) ** 2 for x in values) / (len(values) - 1))


def group_advantages(rewards: list[float], G: int, scale: str = "group", eps: float = 1e-4):
    if not isinstance(rewards, list) or any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in rewards):
        raise ValueError("invalid rewards")
    if isinstance(G, bool) or not isinstance(G, int) or G <= 0 or len(rewards) % G:
        raise ValueError("invalid G")
    if scale not in ("group", "batch", "none") or isinstance(eps, bool) or not isinstance(eps, (int, float)) or not math.isfinite(eps) or eps < 0:
        raise ValueError("invalid scale")
    if not rewards:
        return [], 0.0
    batch_std = _std(rewards)
    values, zero = [], 0
    for offset in range(0, len(rewards), G):
        group = rewards[offset:offset + G]
        mean, std = sum(group) / G, _std(group)
        scale_std = batch_std if scale == "batch" else std
        if scale_std <= 1e-8:
            zero += 1
        denom = 1.0 if scale == "none" else scale_std + eps
        values.extend((r - mean) / denom if denom else 0.0 for r in group)
    return values, zero / (len(rewards) / G)


def clipped_token_loss(ratio: float, adv: float, eps_low: float = 0.2, eps_high: float | None = None) -> float:
    if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in (ratio, adv, eps_low)) or ratio < 0 or eps_low < 0:
        raise ValueError("invalid arguments")
    if eps_high is None:
        eps_high = eps_low
    if isinstance(eps_high, bool) or not isinstance(eps_high, (int, float)) or not math.isfinite(eps_high) or eps_high < 0:
        raise ValueError("invalid eps_high")
    clipped = min(max(ratio, 1 - eps_low), 1 + eps_high)
    return -min(ratio * adv, clipped * adv)


def aggregate_loss(per_token: list[list[float]], mask: list[list[int]], loss_type: str) -> float:
    if not isinstance(per_token, list) or not isinstance(mask, list) or len(per_token) != len(mask) or loss_type not in ("grpo", "dapo"):
        raise ValueError("invalid input")
    kept = []
    for losses, flags in zip(per_token, mask):
        if not isinstance(losses, list) or not isinstance(flags, list) or len(losses) != len(flags):
            raise ValueError("invalid row")
        row = []
        for loss, flag in zip(losses, flags):
            if isinstance(loss, bool) or not isinstance(loss, (int, float)) or not math.isfinite(loss) or type(flag) is not int or flag not in (0, 1):
                raise ValueError("invalid token")
            if flag:
                row.append(loss)
        kept.append(row)
    if loss_type == "dapo":
        values = [x for row in kept for x in row]
        return sum(values) / len(values) if values else 0.0
    return sum(sum(row) / len(row) if row else 0.0 for row in kept) / len(kept) if kept else 0.0
