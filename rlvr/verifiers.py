"""Integer and final-line verifiers."""
import re

_INT = r"(?:0|-[1-9][0-9]*|[1-9][0-9]*)"


def weak_verifier(text: str, answer: str) -> float:
    numbers = re.findall(r"-?[0-9]+", text)
    if not numbers:
        return 0.0
    try:
        return float(int(numbers[-1]) == int(answer))
    except (ValueError, TypeError):
        return 0.0


def verify_integer(text: str, answer: str) -> float:
    if not isinstance(text, str) or not isinstance(answer, str):
        return 0.0
    if not re.fullmatch(_INT, text.strip()) or not re.fullmatch(_INT, answer):
        return 0.0
    return float(text.strip() == answer)


def parse_final_line(text: str) -> int | None:
    if not isinstance(text, str):
        return None
    lines = text.splitlines()
    while lines and not lines[-1].strip():
        lines.pop()
    candidates = [line.lstrip() for line in lines if line.lstrip().startswith("Đáp số:")]
    if len(candidates) != 1 or not lines or not lines[-1].startswith("Đáp số: "):
        return None
    match = re.fullmatch(r"Đáp số: (" + _INT + r")", lines[-1])
    return int(match.group(1)) if match else None


def verify_final_line(text: str, answer: str, truncated: bool = False) -> float:
    if not isinstance(truncated, bool) or truncated or not isinstance(answer, str) or not re.fullmatch(_INT, answer):
        return 0.0
    value = parse_final_line(text)
    return float(value is not None and str(value) == answer)


def is_truncated(completion_ids: list[int], eos_token_id: int, max_len: int) -> bool:
    if not isinstance(completion_ids, list) or any(isinstance(x, bool) or not isinstance(x, int) or x < 0 for x in completion_ids):
        raise ValueError("invalid token ids")
    if isinstance(eos_token_id, bool) or not isinstance(eos_token_id, int) or eos_token_id < 0:
        raise ValueError("invalid eos")
    if isinstance(max_len, bool) or not isinstance(max_len, int) or max_len <= 0:
        raise ValueError("invalid max_len")
    return len(completion_ids) >= max_len and eos_token_id not in completion_ids
