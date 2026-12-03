"""Heuristic character-span finder for the target (and its two parts) inside a context.

The TSVs do not mark the target, and surface forms are inflected ("account books",
"boiled down", "abgehauen", "Abiturzeugnisse", German separable "haut ... ab").
find_spans returns {"full": [(s,e),...], "part1": [...], "part2": [...]} (lists of char spans,
possibly several pieces for separated particle verbs) or None when nothing was found.
Pure Python, no models.
"""
from __future__ import annotations

import re

_V = "aeiouäöüyáéíóúàèâêîôû"
VOWEL_CLASS = f"[{_V}]+"
MAX_GAP_TOKENS = 8


def _stem(word: str, lang: str) -> str:
    w = word.lower()
    if lang == "de":
        for suf in ("en", "n", "e"):
            if w.endswith(suf) and len(w) - len(suf) >= 3:
                return w[: -len(suf)]
        return w
    if w.endswith("e") and len(w) > 3:
        return w[:-1]
    return w


def _ablaut(stem: str) -> str:
    """Regex for a stem whose last vowel group may change (strike/struck, brechen/brach)."""
    ms = list(re.finditer(VOWEL_CLASS, stem))
    if not ms:
        return re.escape(stem)
    m = ms[-1]
    return re.escape(stem[: m.start()]) + VOWEL_CLASS + re.escape(stem[m.end():])


def _search(pat: str, text: str, start: int = 0):
    return re.compile(pat, re.IGNORECASE | re.UNICODE).search(text, start)


def _nn_en(target, mod, head, text):
    sm, sh = re.escape(_stem(mod, "en")), re.escape(_stem(head, "en"))
    m = _search(rf"(?<!\w)({sm}\w*?)([\s\-]*)({sh}\w*)", text)
    if not m:
        return None
    return {"full": [(m.start(1), m.end(3))], "part1": [m.span(1)], "part2": [m.span(3)]}


def _nn_de(target, mod, head, text):
    t = target.lower()
    stem = t[:-2] if len(t) > 7 else t[:-1] if len(t) > 5 else t
    for anchored in (True, False):
        pre = r"(?<!\w)" if anchored else r"(?<=\w)|(?<!\w)"
        m = _search(rf"(?:{pre})({re.escape(stem)}\w*)", text) if anchored else _search(rf"(\w*{re.escape(stem)}\w*)", text)
        if m:
            s, e = m.span(1)
            k = s + len(mod) if text[s:s + len(mod)].lower() == mod.lower() else None
            if k is None:
                return {"full": [(s, e)], "part1": [(s, e)], "part2": [(s, e)]}
            return {"full": [(s, e)], "part1": [(s, k)], "part2": [(k, e)]}
    return None


def _pv(target, base, particle, text, lang):
    part_re = re.compile(rf"(?<!\w){re.escape(particle)}(?!\w)", re.IGNORECASE)
    stem = _stem(base, lang)
    toks = [(m.start(), m.end()) for m in re.finditer(r"\w+", text)]
    base_hit = None
    if lang == "de":
        # fused form: particle + (ge|zu)? + base stem inside one token
        for pat in (re.escape(stem), _ablaut(stem)):
            m = _search(rf"(?<!\w){re.escape(particle)}(?:ge|zu)?\w*?{pat}\w*", text)
            if m:
                s, e = m.span()
                return {"full": [(s, e)], "part1": [(s + len(particle), e)], "part2": [(s, s + len(particle))]}
    for pat in (re.escape(stem), _ablaut(stem)):
        m = _search(rf"(?<!\w)\w*?{pat}\w*", text) if lang == "de" else _search(rf"(?<!\w){pat}\w*", text)
        if m:
            base_hit = m.span()
            break
    if base_hit is None:
        pm = part_re.search(text)
        return {"full": [pm.span()], "part1": [], "part2": [pm.span()]} if pm else None
    # particle token close to the base token (after it in English; either side in German)
    bi = max(i for i, (s, e) in enumerate(toks) if s <= base_hit[0]) if toks else 0
    lo, hi = (bi + 1, bi + 1 + MAX_GAP_TOKENS) if lang == "en" else (max(0, bi - MAX_GAP_TOKENS), len(toks))
    best = None
    for pm in part_re.finditer(text):
        ti = next((i for i, (s, e) in enumerate(toks) if s == pm.start()), None)
        if ti is not None and lo <= ti < hi and (best is None or abs(ti - bi) < abs(best[0] - bi)):
            best = (ti, pm.span())
    if best is None:
        return {"full": [base_hit], "part1": [base_hit], "part2": []}
    full = sorted([base_hit, best[1]])
    return {"full": full, "part1": [base_hit], "part2": [best[1]]}


def find_spans(target: str, part1: str, part2: str, text: str, task: str, lang: str):
    try:
        if task == "nn":
            return (_nn_en if lang == "en" else _nn_de)(target, part1, part2, text)
        return _pv(target, part1, part2, text, lang)
    except re.error:
        return None


def mask_char_spans(offsets: list[tuple[int, int]], spans: list[tuple[int, int]]) -> list[bool]:
    """Token mask from tokenizer offset mapping: a token is in the mask if it overlaps a span."""
    out = []
    for (a, b) in offsets:
        out.append(b > a and any(a < e and b > s for s, e in spans))
    return out
