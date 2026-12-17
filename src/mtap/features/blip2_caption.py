"""BLIP2 captions (Salesforce/blip2-opt-2.7b). Decoding as in the old repo: max_length 50,
beam 3, no sampling. bf16 on GPU. Output keyed by asin; resumable via a partial json."""
import json
from pathlib import Path
from typing import Dict

import torch
from PIL import Image
from tqdm import tqdm

MODEL = "Salesforce/blip2-opt-2.7b"


def generate_captions(image_paths: Dict[str, str], out_json: Path, batch_size=32, device="cuda") -> Dict[str, str]:
    from transformers import Blip2ForConditionalGeneration, Blip2Processor
    out_json = Path(out_json)
    caps = json.loads(out_json.read_text(encoding="utf-8")) if out_json.exists() else {}
    todo = [(a, p) for a, p in sorted(image_paths.items()) if a not in caps]
    if not todo:
        return caps
    proc = Blip2Processor.from_pretrained(MODEL)
    model = Blip2ForConditionalGeneration.from_pretrained(MODEL, torch_dtype=torch.bfloat16).to(device).eval()
    with torch.no_grad():
        for i in tqdm(range(0, len(todo), batch_size), desc="BLIP2"):
            batch = todo[i: i + batch_size]
            imgs, keys = [], []
            for a, p in batch:
                try:
                    imgs.append(Image.open(p).convert("RGB")); keys.append(a)
                except Exception as e:
                    print("bad image", p, e)
            if not imgs:
                continue
            inp = proc(images=imgs, return_tensors="pt").to(device, torch.bfloat16)
            ids = model.generate(**inp, max_length=50, num_beams=3, do_sample=False)
            for k, t in zip(keys, proc.batch_decode(ids, skip_special_tokens=True)):
                caps[k] = t.strip()
            if (i // batch_size) % 20 == 0:
                out_json.write_text(json.dumps(caps), encoding="utf-8")
    out_json.write_text(json.dumps(caps), encoding="utf-8")
    return caps
