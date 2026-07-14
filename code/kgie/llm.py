from __future__ import annotations

import json

from .schema import Entity, Record, Triple


PROMPT = """任务：从输入文本中抽取知识三元组。
允许关系：{relations}
只返回 JSON 数组，每项包含 subject、predicate、object、subject_span、object_span。
字符区间使用左闭右开 [start,end)。无法确定时返回 []，不要创造文本中不存在的实体。
文本：{text}"""


def build_prompt(text: str, relations: list[str]) -> str:
    return PROMPT.format(text=text, relations=json.dumps(relations, ensure_ascii=False))


def validate_llm_output(text: str, raw_output: str) -> Record:
    """Parse an LLM JSON array and reject hallucinated/invalid spans."""
    data = json.loads(raw_output)
    if not isinstance(data, list):
        raise ValueError("LLM output must be a JSON array")
    triples = [Triple.from_dict(x) for x in data]
    entities = set()
    for triple in triples:
        entities.add(Entity(*triple.subject_span, triple.subject, "SUBJECT"))
        entities.add(Entity(*triple.object_span, triple.object, "OBJECT"))
    record = Record("llm-output", text, sorted(entities), triples)
    record.validate()
    return record
