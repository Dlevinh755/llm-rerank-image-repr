import json
from pathlib import Path

import pytest

from llm_rerank.features.viu_reduce import reduce_viu_for_reranker
from llm_rerank.features.viu_structured import clean_raw, flatten, parse_structured, render_bullets

RAW = ("- Product name: X scrub\n- Category: skincare\n- Type/form: scrub\n- Brand: Aveeno\n"
       "- Packaging (primary color, secondary color, container type, closure type): beige, yellow, tube, cap\n"
       "- Size/volume: 144g\n- On-pack claims:\n  - new\n" + "  - 144g\n" * 12 + "  -")


def test_clean_raw_rescues_repeated_claims():
    assert parse_structured(RAW) is None
    p = parse_structured(clean_raw(RAW))
    assert p is not None and p["On-pack claims"] == ["new", "144g"]


def test_clean_raw_keeps_well_formed_output():
    ok = RAW.split("  - 144g")[0] + "  - 144g"
    assert clean_raw(ok) == ok


def test_printed_claim_with_meta_words_is_accepted_but_commentary_is_not():
    base = RAW.split("  - 144g")[0]
    assert parse_structured(base + "  - Use according to the size") is not None
    assert parse_structured(base + "  - new\nNote: the above fields are inferred") is None


@pytest.mark.parametrize("leak", ["  - Unknown", "  -  - Unknown", "  - - unknown", "  -  -  - Unknown."])
def test_reduced_drops_placeholder_claims(leak):
    base = RAW.split("  - 144g")[0]
    red = reduce_viu_for_reranker(render_bullets(parse_structured(base + leak)))
    assert red == reduce_viu_for_reranker(render_bullets(parse_structured(base))) and red.endswith("| new")


def test_reduced_drops_placeholder_glued_to_a_claim():
    raw = RAW.split("  - new")[0] + "  - Your Beauty Without...  - Unknown"
    assert reduce_viu_for_reranker(render_bullets(parse_structured(raw))).endswith("| Your Beauty Without...")


@pytest.mark.parametrize("leak", ["  - Unknown", "  -  - Unknown", "  -  -  - Unknown."])
def test_full_structured_drops_placeholder_claims(leak):
    base = RAW.split("  - 144g")[0]
    assert flatten(parse_structured(base + leak)) == flatten(parse_structured(base))
    glued = base.replace("  - new", "  - Your Beauty...  - Unknown")
    assert flatten(parse_structured(glued)).endswith("Claims: Your Beauty...")
    only = base.replace("  - new", "  -  - Unknown")
    assert "Claims" not in flatten(parse_structured(only))
    assert flatten(parse_structured(base + "  - Unknown Origin")).endswith("new, Unknown Origin")


def test_reduced_keeps_real_text_containing_unknown():
    raw = RAW.split("  - 144g")[0].replace("X scrub", "UNKNOWN WHITNESS") + "  - Unknown Origin"
    red = reduce_viu_for_reranker(render_bullets(parse_structured(raw)))
    assert "UNKNOWN WHITNESS" in red and red.endswith("new, Unknown Origin")


@pytest.mark.parametrize("version", ["structured", "structured_reduced"])
@pytest.mark.parametrize("ds", ["beauty", "sports"])
def test_built_features_have_no_placeholder(ds, version):
    f = Path(__file__).resolve().parents[1] / f"data/processed/{ds}/features/viu_{version}.json"
    if not f.exists():
        pytest.skip("features not pulled")
    red = json.loads(f.read_text(encoding="utf-8"))
    assert not [k for k, v in red.items() if "- unknown" in v.lower() or not v.strip()]

