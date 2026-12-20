"""Structured VIU (7 fields): prompt, parser/validator, one-line flattening.

The model output is multi-line, but an item must occupy ONE line inside the lettered candidate
list, so the stored/used VIU is always a flattened single line. Raw output is kept separately
(features/viu_structured_raw.json) so flattening can be re-derived on CPU without regenerating.

Derived variants (scripts/derive_viu.py):
  structured          flatten(parse(raw))                      labelled fields, Unknown dropped
  structured_reduced  reduce_viu_for_reranker(bullets(parse))  compact "brand | name | type | size | pack | claims"
"""
import re
from typing import Dict, List, Optional

from .viu_clean import (CANON_KEYS, _clean_value, _contains_banned_meta, _dedup_preserve_order,
                        _normalize_key)
from .viu_reduce import drop_placeholders

STRUCTURED_PROMPT = """You are extracting a structured visual description of a product from its e-commerce image, to help a recommender distinguish similar products.

Fill in the fields below using ONLY what is clearly visible in the image (including any text printed on the product or its packaging). If a field is not clearly visible, write "Unknown". Never guess, never infer ingredients, benefits, performance or target users.

Output EXACTLY this format and nothing else:
- Product name: <name as printed on the pack, or Unknown>
- Category: <broad product category>
- Type/form: <specific product type or form>
- Brand: <brand name as printed, or Unknown>
- Packaging (primary color, secondary color, container type, closure type): <four comma-separated values>
- Size/volume: <size or volume as printed, or Unknown>
- On-pack claims:
  - <short claim printed on the pack>
  - <up to 5 claims in total; write "  - Unknown" if none are readable>

Rules:
- One line per field; each value is short (a few words), no sentences, no explanations.
- Copy printed text verbatim or near-verbatim; do not paraphrase marketing language.
- Do not add notes, labels, headings or any text outside the format.
"""

MAX_CLAIMS_FULL = 5
MAX_VALUE_REPEAT = 6
# Words that legitimately recur in a well-formed answer: the field names themselves and "Unknown".
# They are not counted by the repetition check, otherwise a blurry image (7+ "Unknown") would be rejected.
FIELD_WORDS = {"unknown", "product", "name", "category", "type", "form", "brand", "packaging", "primary",
               "secondary", "color", "container", "closure", "size", "volume", "pack", "claims", "on-pack"}
LABELS = {  # short labels used in the flattened line
    "Product name": "Name", "Category": "Category", "Type/form": "Type", "Brand": "Brand",
    CANON_KEYS[4]: "Pack", "Size/volume": "Size", "On-pack claims": "Claims",
}


def clean_raw(raw: str) -> str:
    """Deterministic clean-up applied to EVERY raw output before parsing (decision 2026-12-18, option 1A):
    inside the On-pack claims block, drop empty bullets ("  -", e.g. cut off at max_new_tokens) and bullets
    that repeat an earlier claim verbatim (case-insensitive). Other lines are untouched. For outputs that
    already parsed, the parsed result is unchanged (parse_structured dedups claims anyway)."""
    if not isinstance(raw, str):
        return raw
    out, seen, in_claims = [], set(), False
    for ln in raw.splitlines():
        s = ln.strip()
        if re.match(r"^[-\u2022*]?\s*on-pack claims\s*:", s, re.I):
            in_claims = True; out.append(ln); continue
        if in_claims:
            b = re.match(r"^[-\u2022*]\s*(.*)$", s)
            if b is None and s:
                in_claims = False
            elif b is not None:
                v = b.group(1).strip().lower()
                if not v or v in seen:
                    continue
                seen.add(v)
        out.append(ln)
    return "\n".join(out)


def parse_structured(raw: str) -> Optional[Dict[str, object]]:
    """Canonical dict {CANON_KEY: str, 'On-pack claims': [str]} or None if the output is unusable
    (fewer than 6 of 7 fields, meta commentary, degenerate repetition). Values 'Unknown' are kept."""
    if not isinstance(raw, str) or not raw.strip():
        return None
    if _contains_banned_meta(_without_claim_bullets(raw)):   # claims are printed text, copied verbatim (2026-12-18, A)
        return None
    key_re = re.compile(r"^\s*[-•*]?\s*([^:]{2,120}?)\s*:\s*(.*)$")
    bullet_re = re.compile(r"^\s*[-•*]\s+(.*)$")
    if _values_too_repetitive(raw, key_re):
        return None
    out: Dict[str, object] = {}
    cur = None
    for ln in (l for l in raw.splitlines() if l.strip()):
        m = key_re.match(ln)
        k = _normalize_key(m.group(1)) if m else None
        if m and k:
            cur = k
            val = _clean_value(m.group(2))
            if k == "On-pack claims":
                inline = [p.strip() for p in re.split(r"[;,]", m.group(2)) if p.strip()]
                out[k] = [_clean_value(p) for p in inline]
            else:
                out[k] = val
            continue
        if cur == "On-pack claims":
            b = bullet_re.match(ln)
            if b:
                out.setdefault(cur, []).append(_clean_value(b.group(1).strip(" ,;")))
    if sum(1 for k in CANON_KEYS if k in out) < 6:
        return None
    claims = [c for c in _dedup_preserve_order(out.get("On-pack claims", [])) if c.lower() != "unknown"]
    out["On-pack claims"] = [c[:80].rstrip() for c in claims[:MAX_CLAIMS_FULL]]
    return out


def _without_claim_bullets(raw: str) -> str:
    """raw minus the bullet lines of the On-pack claims block (the meta-commentary check skips them:
    a claim such as 'use ... according to the size' is text printed on the pack, not model commentary)."""
    out, in_claims = [], False
    for ln in raw.splitlines():
        s = ln.strip()
        if re.match(r"^[-\u2022*]?\s*on-pack claims\s*:", s, re.I):
            in_claims = True; out.append(ln); continue
        if in_claims and re.match(r"^[-\u2022*]\s*", s):
            continue
        if s:
            in_claims = False
        out.append(ln)
    return "\n".join(out)


def _values_too_repetitive(raw: str, key_re, max_repeat: int = MAX_VALUE_REPEAT) -> bool:
    """Degenerate-repetition check on the VALUES only (key text of recognised field lines is removed),
    ignoring 'Unknown' and field-name words. A word occurring more than max_repeat times -> degenerate."""
    freq: Dict[str, int] = {}
    for ln in raw.splitlines():
        m = key_re.match(ln)
        text = m.group(2) if (m and _normalize_key(m.group(1))) else ln
        for tok in re.findall(r"[A-Za-z0-9\+\-]{3,}", text.lower()):
            if tok in FIELD_WORDS:
                continue
            freq[tok] = freq.get(tok, 0) + 1
            if freq[tok] > max_repeat:
                return True
    return False


def render_bullets(d: Dict[str, object]) -> str:
    """Canonical multi-line form (input format of reduce_viu_for_reranker)."""
    lines = []
    for k in CANON_KEYS:
        if k == "On-pack claims":
            lines.append(f"- {k}:")
            lines += [f"  - {c}" for c in d.get(k, [])]
        else:
            lines.append(f"- {k}: {d.get(k, 'Unknown')}")
    return "\n".join(lines)


def flatten(d: Dict[str, object]) -> str:
    """One line: 'Name: X; Category: Y; ...; Claims: a, b'. Unknown/empty fields (and Unknown packaging
    sub-values) are dropped."""
    parts: List[str] = []
    for k in CANON_KEYS:
        v = d.get(k)
        if k == "On-pack claims":
            v = ", ".join(drop_placeholders(v)) if v else ""        # "- Unknown" claims (2026-12-20)
        elif k == CANON_KEYS[4] and v:          # packaging: drop Unknown sub-values ("Unknown, Unknown, bottle, cap")
            v = ", ".join(p.strip() for p in str(v).split(",") if p.strip() and p.strip().lower() != "unknown")
        if not v or str(v).strip().lower() == "unknown":
            continue
        parts.append(f"{LABELS[k]}: {v}")
    return "; ".join(parts)
