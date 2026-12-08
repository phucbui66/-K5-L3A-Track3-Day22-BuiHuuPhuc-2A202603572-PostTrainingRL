"""Build default GRPO and DAPO trainer configuration."""
import json
from pathlib import Path


def build_profile(name: str, out_dir: str, seed: int = 22) -> dict:
    if name not in ("grpo", "dapo") or not isinstance(out_dir, str) or not out_dir:
        raise ValueError("invalid profile")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("invalid seed")
    path = Path(__file__).parents[1] / "tests" / "fixtures" / "cp3" / "profile_fields.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    config.update({"output_dir": out_dir, "seed": seed, "fp16": False, "bf16": False})
    config.update({
        "loss_type": name,
        "epsilon": 0.2,
        "epsilon_high": 0.2 if name == "grpo" else 0.28,
        "mask_truncated_completions": name == "dapo",
    })
    return config


def reward_setup(name: str) -> tuple[list[str], list[float]]:
    if name == "grpo":
        names = ["correctness_reward", "format_reward"]
    elif name == "dapo":
        names = ["correctness_reward", "format_reward", "overlong_penalty"]
    else:
        raise ValueError("invalid profile")
    return names, [1.0] * len(names)
