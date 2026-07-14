import pytest

from kgie.llm import build_prompt, validate_llm_output


def test_llm_output_validation_rejects_hallucinated_span():
    raw = '[{"subject":"马云","predicate":"创立","object":"腾讯","subject_span":[0,2],"object_span":[5,7]}]'
    with pytest.raises(ValueError):
        validate_llm_output("马云创立阿里", raw)


def test_prompt_contains_schema_and_text():
    prompt = build_prompt("甲创立乙", ["创立"])
    assert "甲创立乙" in prompt and "创立" in prompt and "[start,end)" in prompt
