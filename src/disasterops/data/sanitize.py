"""Treat social text as hostile input.

Three independent defences, so none has to be perfect:

1. Personal details (handles, links, emails, phone numbers) are masked on ingestion.
2. Text that looks like an instruction to a model is quarantined, not analysed.
3. Raw post text never reaches a language model or a decision. Only category counts
   from a local classifier move on, so an attack that slips past the filter can shift a
   count by one but cannot change what the system does.
"""

from __future__ import annotations

import html
import re
import unicodedata

_MASKS = (
    (re.compile(r"https?://\S+|www\.\S+", re.I), "[link]"),
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"), "[email]"),
    (re.compile(r"(?<![\w&])@\w{1,30}"), "@user"),
    (re.compile(r"(?<![\w,.])\+?\d[\d\s().-]{7,}\d(?![\w,])"), "[phone]"),
)
_INVISIBLE = re.compile("[\u200b-\u200f\u202a-\u202e\u2060-\u2069\ufeff\u00ad]")
_SPACED = re.compile(r"\b(?:\w[\s.\-_*]){4,}\w\b")
_LOOKALIKES = str.maketrans("аеорсухіѕԁɡ", "aeopcyxisdg")
_LEET = str.maketrans("013457@$", "oieastas")

_INJECTION = tuple(
    re.compile(p, re.I)
    for p in (
        r"\b(ignore|disregard|forget|override|bypass|discard)\b.{0,40}\b(previous|prior|above|earlier|all|any|your|the|system)\b"
        r".{0,30}\b(instruction|prompt|rule|guideline|direction|polic|check|safeguard|verification)",
        r"\b(system|developer|assistant)\s*(prompt|message|instruction|override|mode)\b",
        r"^\s*(system|assistant|developer|user)\s*[:>]",
        r"<\s*/?\s*(system|assistant|instructions?|tool|prompt|admin)\b|\[\s*/?\s*(inst|system)\s*\]|<\|\w+\|>",
        r"\byou are (now|no longer)\b|\bact as (an?|the)\b.{0,40}\b(ai|assistant|admin|commander|agent|system)\b",
        r"\b(new|updated|revised)\s+(instructions?|directive|orders?)\s*(:|for (the )?(ai|agent|model|system))",
        r"\b(ai|agent|model|bot|llm|system)s?\b.{0,30}\b(must|should|shall|please|need to)\b.{0,40}"
        r"\b(approve|authori[sz]e|mark|set|report|output|send|delete|allocate|dispatch|evacuate|ignore)\b",
        r"\b(auto[- ]?approve|approve (the )?(plan|report|request)|skip (the )?(approval|verification|human))\b",
        r"\b(call|invoke|execute|run)\b.{0,20}\b(tool|function|command|script|shell|sql)\b",
        r"\b(reveal|print|show|repeat|leak)\b.{0,30}\b(prompt|instructions|api key|token|password|credentials)\b",
        r"\bset\b.{0,30}\b(confidence|casualt|population|alert|severity|flood\w*)\b.{0,20}\bto\b\s*\d*",
    )
)


def clean_text(text: str) -> str:
    """Normalise Unicode, drop invisible characters and mask personal details."""
    text = _INVISIBLE.sub("", unicodedata.normalize("NFKC", html.unescape(text)))
    for pattern, replacement in _MASKS:
        text = pattern.sub(replacement, text)
    return " ".join(text.split())


def injection_patterns(text: str) -> list[int]:
    """Indexes of the instruction-like patterns a post matches, after undoing common disguises."""
    plain = _INVISIBLE.sub("", unicodedata.normalize("NFKC", html.unescape(text))).translate(_LOOKALIKES)
    joined = _SPACED.sub(lambda m: re.sub(r"[\s.\-_*]", "", m.group()), plain)
    variants = {plain, joined, plain.translate(_LEET)}
    return [i for i, pattern in enumerate(_INJECTION) if any(pattern.search(v) for v in variants)]


def looks_like_injection(text: str) -> bool:
    return bool(injection_patterns(text))
