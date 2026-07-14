from __future__ import annotations

import json
from pathlib import Path

from .schema import Entity, Record, Triple, write_jsonl


def _find_all(text: str, value: str) -> list[tuple[int, int]]:
    spans, start = [], 0
    while value and (index := text.find(value, start)) >= 0:
        spans.append((index, index + len(value)))
        start = index + 1
    return spans


def convert_cluener(input_dir: str | Path, output_dir: str | Path) -> None:
    input_dir, output_dir = Path(input_dir), Path(output_dir)
    for split in ("train", "dev", "test"):
        source = input_dir / f"{split}.json"
        if not source.exists():
            continue
        records = []
        with source.open(encoding="utf-8") as file:
            for index, line in enumerate(file):
                raw = json.loads(line)
                text, entities = raw["text"], []
                for entity_type, mentions in raw.get("label", {}).items():
                    for mention, spans in mentions.items():
                        for start, end_inclusive in spans:
                            entities.append(Entity(start, end_inclusive + 1, mention, entity_type))
                records.append(Record(f"cluener-{split}-{index}", text, sorted(set(entities))))
        write_jsonl(records, output_dir / f"{split}.jsonl")


def convert_duie(input_dir: str | Path, output_dir: str | Path) -> None:
    input_dir, output_dir = Path(input_dir), Path(output_dir)
    candidates = {"train": ["train_data.json", "duie_train.json"],
                  "dev": ["dev_data.json", "duie_dev.json"],
                  "test": ["test_data.json", "duie_test.json"]}
    for split, names in candidates.items():
        source = next((input_dir / name for name in names if (input_dir / name).exists()), None)
        if source is None:
            continue
        records = []
        with source.open(encoding="utf-8") as file:
            for index, line in enumerate(file):
                raw, triples, entities = json.loads(line), [], set()
                text = raw["text"]
                for spo in raw.get("spo_list", []):
                    subject, predicate = spo["subject"], spo["predicate"]
                    obj = spo["object"]
                    if isinstance(obj, dict):
                        if set(obj) != {"@value"}:
                            continue  # Complex DuIE values are deliberately out of v1 scope.
                        obj = obj["@value"]
                    subject_spans, object_spans = _find_all(text, subject), _find_all(text, str(obj))
                    if not subject_spans or not object_spans:
                        continue
                    s_span, o_span = subject_spans[0], object_spans[0]
                    s_type = str(spo.get("subject_type", "SUBJECT"))
                    o_type_raw = spo.get("object_type", "OBJECT")
                    o_type = str(o_type_raw.get("@value", "OBJECT") if isinstance(o_type_raw, dict) else o_type_raw)
                    entities.add(Entity(*s_span, subject, s_type))
                    entities.add(Entity(*o_span, str(obj), o_type))
                    triples.append(Triple(subject, predicate, str(obj), s_span, o_span))
                records.append(Record(f"duie-{split}-{index}", text, sorted(entities), sorted(set(triples))))
        write_jsonl(records, output_dir / f"{split}.jsonl")
