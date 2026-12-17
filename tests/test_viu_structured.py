from llm_rerank.features.viu_clean import CANON_KEYS
from llm_rerank.features.viu_reduce import reduce_viu_for_reranker
from llm_rerank.features.viu_structured import flatten, parse_structured, render_bullets, STRUCTURED_PROMPT

GOOD = """- Product name: Suave Moroccan Infusion
- Category: Hair care
- Type/form: shampoo
- Brand: Suave
- Packaging (primary color, secondary color, container type, closure type): gold, gold, bottle, flip-top cap
- Size/volume: 32 fl oz
- On-pack claims:
  - Color Protect
  - Moroccan Argan Oil
"""


def test_parse_good_and_flatten_one_line():
    d = parse_structured(GOOD)
    assert d["Brand"] == "Suave" and d["On-pack claims"] == ["Color Protect", "Moroccan Argan Oil"]
    flat = flatten(d)
    assert "\n" not in flat and flat.startswith("Name: Suave Moroccan Infusion; Category: Hair care")
    assert flat.endswith("Claims: Color Protect, Moroccan Argan Oil")


def test_unknown_fields_dropped():
    raw = GOOD.replace("Suave\n- Packaging", "Unknown\n- Packaging").replace("32 fl oz", "Unknown")
    flat = flatten(parse_structured(raw))
    assert "Brand:" not in flat and "Size:" not in flat


def test_reduced_roundtrip():
    red = reduce_viu_for_reranker(render_bullets(parse_structured(GOOD)))
    assert "\n" not in red and "Suave" in red and "shampoo" in red


def test_rejects_garbage_and_meta():
    assert parse_structured("") is None
    assert parse_structured("a pink tube") is None
    assert parse_structured(GOOD + "\nNote: the above fields were inferred") is None
    assert parse_structured("\n".join(GOOD.splitlines()[:3])) is None          # too few fields


def test_prompt_mentions_every_canonical_field():
    for k in CANON_KEYS:
        assert k in STRUCTURED_PROMPT
