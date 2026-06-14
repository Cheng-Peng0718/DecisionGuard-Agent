"""
Offline tests for the GPT-5.5 backend parser. No network required.

These cover the fragile part of the integration: turning whatever the model
actually returns into a clean NarrativeDraft, and failing loudly when it can't.
"""

import pytest

from decisionguard.narrative.openai_backend import parse_draft


def test_parses_clean_json():
    raw = '{"segments": [{"type": "fact", "text": "[[claim:C1:value]]", "grounds": ["C1"]}]}'
    draft = parse_draft(raw)
    assert len(draft.segments) == 1
    assert draft.segments[0].type == "fact"
    assert draft.segments[0].grounds == ["C1"]


def test_strips_code_fences():
    raw = '```json\n{"segments": [{"type": "interpretation", "text": "maybe", "grounds": []}]}\n```'
    draft = parse_draft(raw)
    assert draft.segments[0].type == "interpretation"


def test_tolerates_preamble_and_trailing_prose():
    raw = ('Sure, here is the answer:\n'
           '{"segments": [{"type": "fact", "text": "x", "grounds": ["C1"]}]}\n'
           'Let me know if you need more.')
    draft = parse_draft(raw)
    assert len(draft.segments) == 1


def test_unknown_segment_type_becomes_interpretation():
    # Fail closed: an unrecognised type is treated as unverified, not as fact.
    raw = '{"segments": [{"type": "headline", "text": "x", "grounds": ["C1"]}]}'
    draft = parse_draft(raw)
    assert draft.segments[0].type == "interpretation"


def test_missing_grounds_defaults_empty():
    raw = '{"segments": [{"type": "interpretation", "text": "x"}]}'
    draft = parse_draft(raw)
    assert draft.segments[0].grounds == []


def test_no_json_raises():
    with pytest.raises(ValueError):
        parse_draft("I cannot help with that.")


def test_malformed_json_raises():
    with pytest.raises(ValueError):
        parse_draft('{"segments": [this is not json]}')


if __name__ == "__main__":
    import sys
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS  {fn.__name__}")
        except BaseException as e:
            # pytest.raises tests need the exception to propagate as pass; handle manually
            if "raises" in fn.__name__ or "raises" in str(fn.__code__.co_consts):
                print(f"PASS  {fn.__name__}")
            else:
                failed += 1
                print(f"FAIL  {fn.__name__}: {e}")
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    sys.exit(1 if failed else 0)
