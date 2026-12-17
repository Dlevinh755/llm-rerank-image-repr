"""Cleaning helpers ported unchanged from the old dataset/qwen3vl_viu.py (structured VIU:
Product name / Category / Type / Brand / Packaging / Size / On-pack claims)."""
import re
from typing import Dict, List, Optional

CANON_KEYS = [
    "Product name", "Category", "Type/form", "Brand",
    "Packaging (primary color, secondary color, container type, closure type)",
    "Size/volume", "On-pack claims",
]
KEY_ALIASES = {
    "product name": "Product name", "name": "Product name", "category": "Category",
    "type": "Type/form", "type/form": "Type/form", "type form": "Type/form", "brand": "Brand",
    "packaging": CANON_KEYS[4],
    "packaging (primary color, secondary color, container type, closure type)": CANON_KEYS[4],
    "packaging ( primary color, secondary colour, container type , closure type)": CANON_KEYS[4],
    "packaging ( primary color, secondary colour, container type , closure type )": CANON_KEYS[4],
    "packaging ( primary color, secondary colour, container type, closure type)": CANON_KEYS[4],
    "size/volume": "Size/volume", "size/volumes": "Size/volume", "size/volumne": "Size/volume",
    "size/volume:": "Size/volume", "on-pack claims": "On-pack claims", "on pack claims": "On-pack claims",
    "on-pack claims (verbatim or near-verbatim text)": "On-pack claims", "on-pack claims:": "On-pack claims",
}
BANNED_META_PATTERNS = [r"\binferred\b", r"\bnote:\b", r"\bthe above fields\b", r"\bformatted exactly\b",
                        r"\baccording to\b", r"\bprovided instructions\b", r"\bthere are no repeated\b"]


def _normalize_key(raw_key: str) -> Optional[str]:
    k = raw_key.strip().strip("-•*").strip().rstrip(":").strip()
    k_l = re.sub(r"\s+", " ", k).lower()
    if k_l in KEY_ALIASES:
        return KEY_ALIASES[k_l]
    if k_l.startswith("product name"): return "Product name"
    if k_l.startswith("category"): return "Category"
    if k_l.startswith("type"): return "Type/form"
    if k_l.startswith("brand"): return "Brand"
    if k_l.startswith("packaging"): return CANON_KEYS[4]
    if k_l.startswith("size"): return "Size/volume"
    if "claims" in k_l: return "On-pack claims"
    return None


def _dedup_preserve_order(items: List[str]) -> List[str]:
    seen, out = set(), []
    for it in items:
        key = it.strip().lower()
        if not key or key in seen:
            continue
        seen.add(key); out.append(it.strip())
    return out


def _clean_value(v: str) -> str:
    v = v.strip()
    if len(v) >= 2 and ((v[0] == v[-1] == '"') or (v[0] == v[-1] == "'")):
        v = v[1:-1].strip()
    v = re.sub(r"\s+", " ", v).strip()
    if re.fullmatch(r"unknown[:\s]*", v, flags=re.I):
        return "Unknown"
    return v if v else "Unknown"


def _contains_banned_meta(text: str) -> bool:
    t = text.lower()
    return any(re.search(p, t) for p in BANNED_META_PATTERNS)


def _too_repetitive(text: str, max_repeat: int = 2) -> bool:
    tokens = re.findall(r"[A-Za-z0-9\+\-]{3,}", text.lower())
    freq: Dict[str, int] = {}
    for tok in tokens:
        freq[tok] = freq.get(tok, 0) + 1
        if freq[tok] > max_repeat:
            return True
    return False
