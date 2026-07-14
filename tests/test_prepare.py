import json

from kgie.prepare import convert_cluener, convert_duie
from kgie.schema import read_jsonl


def test_convert_cluener_changes_inclusive_end_to_exclusive(tmp_path):
    source, output = tmp_path / "raw", tmp_path / "out"
    source.mkdir()
    row = {"text": "去北京", "label": {"address": {"北京": [[1, 2]]}}}
    (source / "train.json").write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    convert_cluener(source, output)
    entity = read_jsonl(output / "train.jsonl")[0].entities[0]
    assert (entity.start, entity.end, entity.text) == (1, 3, "北京")


def test_convert_duie_skips_complex_object_values(tmp_path):
    source, output = tmp_path / "raw", tmp_path / "out"
    source.mkdir()
    rows = [
        {"text": "甲创立乙", "spo_list": [{"subject": "甲", "predicate": "创立", "object": {"@value": "乙"}}]},
        {"text": "甲值乙", "spo_list": [{"subject": "甲", "predicate": "数值", "object": {"@value": "乙", "单位": "个"}}]},
    ]
    (source / "train_data.json").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows), encoding="utf-8")
    convert_duie(source, output)
    records = read_jsonl(output / "train.jsonl")
    assert len(records[0].triples) == 1
    assert records[1].triples == []
