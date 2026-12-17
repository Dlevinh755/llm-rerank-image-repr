"""Read-only access to a processed dataset: item text, caption, VIU, splits.

Features are cached BY ASIN (stable across runs), under <data>/features/:
  blip2_caption.json      {asin: caption}
  viu_<version>.json      {asin: viu}
"""
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional


@dataclass
class ItemStore:
    root: Path
    items: Dict[int, dict]                      # item_id -> {asin, text, image_url}
    caption: Dict[str, str] = field(default_factory=dict)   # asin -> caption
    viu: Dict[str, str] = field(default_factory=dict)       # asin -> viu
    viu_version: Optional[str] = None

    @classmethod
    def load(cls, root, viu_version: Optional[str] = None):
        root = Path(root)
        items = {int(k): v for k, v in json.loads((root / "items.json").read_text(encoding="utf-8")).items()}
        fdir = root / "features"
        cap, viu = {}, {}
        if (fdir / "blip2_caption.json").exists():
            cap = json.loads((fdir / "blip2_caption.json").read_text(encoding="utf-8"))
        if viu_version and (fdir / f"viu_{viu_version}.json").exists():
            viu = json.loads((fdir / f"viu_{viu_version}.json").read_text(encoding="utf-8"))
        return cls(root, items, cap, viu, viu_version)

    def text(self, item_id: int) -> str:
        return self.items[int(item_id)]["text"]

    def asin(self, item_id: int) -> str:
        return self.items[int(item_id)]["asin"]

    def image_part(self, item_id: int, mode: str) -> Optional[str]:
        """Caption / VIU for the item, or None when mode == 'text'.
        Raises (never falls back silently) if the feature is missing -- bug C1."""
        if mode == "text":
            return None
        asin = self.asin(item_id)
        src = {"caption": self.caption, "viu": self.viu}[mode]
        val = src.get(asin)
        if not val or not str(val).strip():
            raise KeyError(f"missing {mode} for item {item_id} (asin {asin})")
        return str(val).strip()

    def n_items(self) -> int:
        return len(self.items)


def load_splits(root) -> Dict[int, dict]:
    return {int(k): v for k, v in json.loads((Path(root) / "splits.json").read_text(encoding="utf-8")).items()}
