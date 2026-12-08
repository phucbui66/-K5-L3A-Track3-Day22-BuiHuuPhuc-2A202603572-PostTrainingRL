"""Conversational reward callbacks for TRL."""
from rlvr.verifiers import verify_final_line, parse_final_line


def _texts(completions):
    if not isinstance(completions, list):
        raise ValueError("invalid completions")
    texts = []
    for completion in completions:
        if not isinstance(completion, list) or not completion or not isinstance(completion[0], dict):
            raise ValueError("invalid completion")
        content = completion[0].get("content")
        if not isinstance(content, str):
            raise ValueError("invalid content")
        texts.append(content)
    return texts


def correctness_reward(completions, answer, completion_ids, **kwargs) -> list[float]:
    texts = _texts(completions)
    if not isinstance(answer, list) or not isinstance(completion_ids, list) or len(texts) != len(answer) or len(texts) != len(completion_ids):
        raise ValueError("batch lengths")
    max_len = kwargs.get("max_len", 128)
    eos = set()
    if kwargs.get("eos_token_id") is not None:
        eos.add(kwargs["eos_token_id"])
    eos.update(kwargs.get("eos_token_ids") or [])
    result = []
    for text, ans, ids in zip(texts, answer, completion_ids):
        if not isinstance(ans, str) or not isinstance(ids, list):
            raise ValueError("invalid batch")
        truncated = len(ids) >= max_len and not any(token in eos for token in ids)
        result.append(float(verify_final_line(text, ans, truncated)))
    return result


def format_reward(completions, **kwargs) -> list[float]:
    return [0.1 if parse_final_line(text) is not None else 0.0 for text in _texts(completions)]


def overlong_penalty(completion_ids, max_len: int = 128, cache: int = 16, **kwargs) -> list[float]:
    if isinstance(max_len, bool) or not isinstance(max_len, int) or max_len <= 0:
        raise ValueError("invalid max_len")
    if isinstance(cache, bool) or not isinstance(cache, int) or not 1 <= cache <= max_len:
        raise ValueError("invalid cache")
    start = max_len - cache
    result = []
    for ids in completion_ids:
        if not isinstance(ids, list) or any(isinstance(x, bool) or not isinstance(x, int) or x < 0 for x in ids):
            raise ValueError("invalid token ids")
        length = len(ids)
        result.append(0.0 if length <= start else -1.0 if length >= max_len else -(length - start) / cache)
    return result
