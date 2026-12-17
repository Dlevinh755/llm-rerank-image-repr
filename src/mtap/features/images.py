"""Image download + verification (ported from old dataset/utils.py: one request per image,
PIL verify). Files are named <asin>.<ext> so features can be keyed by asin."""
import os
import socket
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
from pathlib import Path
from typing import Dict

from PIL import Image
from tqdm import tqdm


def _ext(url: str) -> str:
    ext = url.split(".")[-1].split("?")[0].lower()
    return ext if ext in ("jpg", "jpeg", "png", "gif", "webp") else "jpg"


def download_image(url: str, save_path: str, timeout=10, retry=3) -> bool:
    if not url or not url.strip():
        return False
    for _ in range(retry):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                if r.status != 200:
                    continue
                data = r.read()
            Image.open(BytesIO(data)).verify()
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            with open(save_path, "wb") as f:
                f.write(data)
            return True
        except (socket.timeout, Exception):
            continue
    return False


def download_all(items: Dict[int, dict], folder: Path, workers=20) -> Dict[str, str]:
    """items: item_id -> {asin, image_url}. Returns asin -> local path for valid images.
    Existing files are kept (resumable)."""
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    ok, todo = {}, []
    for it in items.values():
        dst = folder / f"{it['asin']}.{_ext(it['image_url'] or '')}"
        if dst.exists():
            ok[it["asin"]] = str(dst)
        else:
            todo.append((it["asin"], it["image_url"], str(dst)))
    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(download_image, u, p): (a, p) for a, u, p in todo}
        for f in tqdm(as_completed(futs), total=len(futs), desc="images"):
            a, p = futs[f]
            if f.result():
                ok[a] = p
    return ok
