"""Item text processing. Ported from the old repo's dataset/utils.py (logic unchanged)."""
import re


def normalize_text(text: str) -> str:
    """Lowercase, replace non-alphanumerics with spaces, collapse whitespace."""
    if not text or not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def truncate_text(text: str, max_length: int, from_end: bool = True) -> str:
    if not text or not isinstance(text, str):
        return ""
    if len(text) <= max_length:
        return text
    if from_end:
        return text[: max_length - 3] + "..."
    return "..." + text[-(max_length - 3):]


def process_item_text(title: str, description: str, max_length: int = 256) -> str:
    """title + description -> normalize -> truncate to max_length characters."""
    title = str(title).strip() if title else ""
    description = str(description).strip() if description else ""
    text = f"{title} {description}".strip()
    if not text:
        return ""
    text = normalize_text(text)
    return truncate_text(text, max_length, from_end=True)
