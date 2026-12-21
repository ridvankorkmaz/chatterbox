"""Shared input handling for speech synthesis."""

import re
from dataclasses import replace


def request_conditionals(conds, exaggeration=None):
    """Keep cached embeddings, emotion and decoder state local to one request."""
    if conds is None:
        raise ValueError("Please prepare_conditionals first or specify audio_prompt_path")
    t3 = replace(conds.t3)
    if exaggeration is not None:
        t3.emotion_adv = t3.speaker_emb.new_full((1, 1, 1), float(exaggeration))
    return replace(conds, t3=t3, gen=conds.gen.copy())


# Keep individual calls within a 300-character synthesis window.
# Token counts can be much higher, particularly after Cangjie conversion.
_MAX_CHARS = 300
_SENTENCE_END = re.compile(r"[.!?](?=\s)|[。！？؟।]")
_SPACE = re.compile(r"\s")


def _split_at(text, limit):
    for pattern in (_SENTENCE_END, _SPACE):
        ends = [m.end() for m in pattern.finditer(text[:limit + 1]) if m.end() <= limit]
        if ends:
            return ends[-1]
    return limit


def text_chunks(text, encode, max_tokens):
    """Yield complete, independently tokenized chunks without truncation."""
    text = text.strip()
    if not text:
        raise ValueError("Text must contain non-whitespace characters")
    while text:
        end = len(text) if len(text) <= _MAX_CHARS else _split_at(text, _MAX_CHARS)
        while True:
            tokens = encode(text[:end].strip())
            if tokens.size(-1) <= max_tokens:
                break
            if end == 1:
                raise ValueError("A single character exceeds the model's text token limit")
            end = _split_at(text, end // 2)
        yield tokens
        text = text[end:].lstrip()
