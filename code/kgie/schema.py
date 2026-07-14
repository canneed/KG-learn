from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True, order=True)
class Entity:
    start: int
    end: int
    text: str
    type: str

    @classmethod
    def from_dict(cls, data: dict) -> "Entity":
        return cls(int(data["start"]), int(data["end"]), str(data["text"]), str(data["type"]))


@dataclass(frozen=True, order=True)
class Triple:
    subject: str
    predicate: str
    object: str
    subject_span: tuple[int, int]
    object_span: tuple[int, int]

    @classmethod
    def from_dict(cls, data: dict) -> "Triple":
        return cls(
            str(data["subject"]), str(data["predicate"]), str(data["object"]),
            tuple(map(int, data["subject_span"])), tuple(map(int, data["object_span"])),
        )


@dataclass
class Record:
    id: str
    text: str
    entities: list[Entity] = field(default_factory=list)
    triples: list[Triple] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict, validate: bool = True) -> "Record":
        record = cls(
            id=str(data["id"]), text=str(data["text"]),
            entities=[Entity.from_dict(x) for x in data.get("entities", [])],
            triples=[Triple.from_dict(x) for x in data.get("triples", [])],
        )
        if validate:
            record.validate()
        return record

    def validate(self) -> None:
        for entity in self.entities:
            _validate_span(self.text, entity.start, entity.end, entity.text, "entity")
        for triple in self.triples:
            _validate_span(self.text, *triple.subject_span, triple.subject, "subject")
            _validate_span(self.text, *triple.object_span, triple.object, "object")

    def to_dict(self) -> dict:
        data = asdict(self)
        for triple in data["triples"]:
            triple["subject_span"] = list(triple["subject_span"])
            triple["object_span"] = list(triple["object_span"])
        return data


def _validate_span(text: str, start: int, end: int, expected: str, name: str) -> None:
    if not (0 <= start < end <= len(text)):
        raise ValueError(f"invalid {name} span [{start}, {end}) for text length {len(text)}")
    if text[start:end] != expected:
        raise ValueError(f"{name} span text {text[start:end]!r} != {expected!r}")


def read_jsonl(path: str | Path, validate: bool = True) -> list[Record]:
    records = []
    with Path(path).open(encoding="utf-8") as file:
        for line_no, line in enumerate(file, 1):
            if line.strip():
                try:
                    records.append(Record.from_dict(json.loads(line), validate=validate))
                except Exception as exc:
                    raise ValueError(f"{path}:{line_no}: {exc}") from exc
    return records


def write_jsonl(records: Iterable[Record], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for record in records:
            record.validate()
            file.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")
