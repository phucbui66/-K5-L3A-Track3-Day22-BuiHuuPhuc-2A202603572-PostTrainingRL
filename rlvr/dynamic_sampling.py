"""Online Dynamic Sampling of DAPO as a pure-Python batch planner."""
import math


def is_signal_group(rewards: list[float], tol: float = 1e-6) -> bool:
    if not isinstance(rewards, list) or len(rewards) < 2 or any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in rewards):
        raise ValueError("invalid rewards")
    if isinstance(tol, bool) or not isinstance(tol, (int, float)) or not math.isfinite(tol) or tol < 0:
        raise ValueError("invalid tol")
    return max(rewards) - min(rewards) > tol


class DynamicSampler:
    def __init__(self, need: int, max_rounds: int = 3, tol: float = 1e-6):
        if isinstance(need, bool) or not isinstance(need, int) or need <= 0:
            raise ValueError("invalid need")
        if isinstance(max_rounds, bool) or not isinstance(max_rounds, int) or max_rounds <= 0:
            raise ValueError("invalid max_rounds")
        if isinstance(tol, bool) or not isinstance(tol, (int, float)) or not math.isfinite(tol) or tol < 0:
            raise ValueError("invalid tol")
        self.need, self.max_rounds, self.tol = need, max_rounds, tol
        self.rounds = self.groups_generated = 0
        self._kept, self._spare = [], []

    def offer(self, group_rewards: list[list[float]]) -> list[int]:
        if self.done():
            raise RuntimeError("sampler is done")
        if not isinstance(group_rewards, list):
            raise ValueError("invalid groups")
        selected = []
        for offset, rewards in enumerate(group_rewards):
            index = self.groups_generated + offset
            if is_signal_group(rewards, self.tol) and len(self._kept) < self.need:
                self._kept.append(index)
                selected.append(index)
            elif not is_signal_group(rewards, self.tol):
                self._spare.append(index)
        self.rounds += 1
        self.groups_generated += len(group_rewards)
        return selected

    def done(self) -> bool:
        return len(self._kept) >= self.need or self.rounds >= self.max_rounds

    def missing(self) -> int:
        return max(0, self.need - len(self._kept))

    def take(self) -> dict:
        if not self.done():
            raise RuntimeError("sampler is not done")
        filled = self._spare[:self.missing()]
        return {"kept": list(self._kept), "filled": filled, "rounds": self.rounds,
                "groups_generated": self.groups_generated, "need": self.need,
                "signal_rate": len(self._kept) / self.need}
