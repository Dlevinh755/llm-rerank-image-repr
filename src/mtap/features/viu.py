"""VIU generation with Qwen3-VL-4B-Instruct (bf16).

DECISION (2026-12-18): the paper's VIU prompt cannot be recovered, so VIU is regenerated with
documented prompts instead of reusing the old Kaggle file. Variants (E3):
  * sentence_v1        one-sentence prompt, ported from old dataset/qwen3vl_viu.py (VIU_PROMPT)
  * structured         NEW 7-field prompt (viu_structured.STRUCTURED_PROMPT), flattened to one line -> MAIN "VD"
  * structured_reduced derived from `structured` on CPU (no extra generation)
The main variant is fixed BEFORE running E1; never tune a prompt on test results. Never overwrite a version.
Decoding: sentence_v1 = old "Option A" (greedy, repetition_penalty 1.10, no_repeat_ngram 4, 160 tokens).
structured = greedy, repetition_penalty 1.0, no n-gram block (a penalty would punish the format tokens
"-" and ":"), 220 tokens; outputs failing parse_structured are retried with penalty 1.05 then 1.10.
Images resized to <=448px.
"""
import json
from pathlib import Path
from typing import Callable, Dict, Optional

import torch
from PIL import Image
from tqdm import tqdm

from .viu_structured import STRUCTURED_PROMPT

MODEL = "Qwen/Qwen3-VL-4B-Instruct"

PROMPTS = {
    "sentence_v1": """You are generating a visual cue for recommendation reranking.

Describe ONLY the most visually distinctive aspects of the product and its packaging
that help distinguish it from other similar products.

Focus on:
- Product category or type if clearly visible
- One or two dominant visual cues (e.g., color, shape, design style)
- Overall visual positioning (e.g., minimalist, professional, playful, clinical),
  ONLY if strongly suggested by visible design cues

STRICT rules:
- Use at most ONE short sentence (max 20–25 words).
- Do NOT explain function, benefits, or usage.
- Do NOT infer ingredients, performance, or target users.
- Do NOT mention packaging details unless they are visually distinctive.
- Do NOT add brand slogans or marketing language.
- Prefer omission over guessing.

Output ONLY the sentence. No labels, no extra text.
""",
    "structured": STRUCTURED_PROMPT,
}
# per-prompt decoding: (repetition_penalty, no_repeat_ngram_size, max_new_tokens)
DECODING = {"sentence_v1": (1.10, 4, 160), "structured": (1.0, 0, 220)}
RETRY_PENALTIES = (1.05, 1.10)


def _load_img(path, max_size=448):
    img = Image.open(path).convert("RGB")
    w, h = img.size
    if max(w, h) > max_size:
        s = max_size / max(w, h)
        img = img.resize((int(w * s), int(h * s)), Image.Resampling.LANCZOS)
    return img


def generate_viu(image_paths: Dict[str, str], out_json: Path, prompt_name: str,
                 batch_size=8, device="cuda",
                 validator: Optional[Callable[[str], bool]] = None) -> Dict[str, str]:
    """Greedy generation keyed by asin, resumable. With a validator, invalid outputs are retried
    one by one with RETRY_PENALTIES; items still invalid are stored as-is and reported by the caller."""
    if prompt_name not in PROMPTS:
        raise KeyError(f"unknown VIU prompt {prompt_name!r}; known: {list(PROMPTS)}")
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    out_json = Path(out_json)
    res = json.loads(out_json.read_text(encoding="utf-8")) if out_json.exists() else {}
    todo = [(a, p) for a, p in sorted(image_paths.items()) if a not in res]
    if not todo:
        return res
    proc = AutoProcessor.from_pretrained(MODEL)
    proc.tokenizer.padding_side = "left"
    model = Qwen3VLForConditionalGeneration.from_pretrained(MODEL, torch_dtype=torch.bfloat16).to(device).eval()
    rp, ng, max_new_tokens = DECODING[prompt_name]
    base_gen = dict(do_sample=False, num_beams=1, use_cache=True, max_new_tokens=max_new_tokens,
                    pad_token_id=proc.tokenizer.eos_token_id)

    def run(batch, rep_penalty=rp):
        gen = dict(base_gen, repetition_penalty=rep_penalty)
        if ng:
            gen["no_repeat_ngram_size"] = ng
        msgs = [[{"role": "user", "content": [{"type": "image", "image": _load_img(p)},
                                              {"type": "text", "text": PROMPTS[prompt_name]}]}]
                for _, p in batch]
        inp = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                       return_dict=True, return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            out = model.generate(**inp, **gen)
        trimmed = [o[len(i):] for i, o in zip(inp["input_ids"], out)]
        return [t.strip() for t in proc.batch_decode(trimmed, skip_special_tokens=True,
                                                      clean_up_tokenization_spaces=False)]

    for i in tqdm(range(0, len(todo), batch_size), desc="VIU"):
        batch = todo[i: i + batch_size]
        try:
            texts = run(batch)
        except Exception as e:           # batch failed -> one by one
            print("batch failed, falling back:", e)
            texts = []
            for b in batch:
                try:
                    texts.append(run([b])[0])
                except Exception as e2:
                    print("item failed", b[0], e2); texts.append("")
        for (a, p), t in zip(batch, texts):
            if t and validator and not validator(t):
                for pen in RETRY_PENALTIES:
                    try:
                        t2 = run([(a, p)], rep_penalty=pen)[0]
                    except Exception as e3:
                        print("retry failed", a, e3); continue
                    if validator(t2):
                        t = t2
                        break
            if t:
                res[a] = t
        if (i // batch_size) % 20 == 0:
            out_json.write_text(json.dumps(res), encoding="utf-8")
    out_json.write_text(json.dumps(res), encoding="utf-8")
    return res
