from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import permutations

import torch
from torch.utils.data import Dataset

from .metrics import entities_to_bio_tags
from .schema import Record


PAD, UNK = "<PAD>", "<UNK>"


def build_vocab(records: list[Record], min_frequency: int = 1) -> dict[str, int]:
    counts = Counter(char for record in records for char in record.text)
    chars = sorted(char for char, count in counts.items() if count >= min_frequency)
    return {token: index for index, token in enumerate([PAD, UNK, *chars])}


def build_tag_map(records: list[Record]) -> dict[str, int]:
    types = sorted({entity.type for record in records for entity in record.entities})
    return {tag: index for index, tag in enumerate(["O", *[x for t in types for x in (f"B-{t}", f"I-{t}")]])}


class CharNERDataset(Dataset):
    def __init__(self, records: list[Record], vocab: dict[str, int], tag_to_id: dict[str, int], max_length: int):
        self.records, self.vocab, self.tag_to_id, self.max_length = records, vocab, tag_to_id, max_length

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict:
        record = self.records[index]
        text = record.text[: self.max_length]
        entities = [x for x in record.entities if x.end <= len(text)]
        return {"id": record.id, "text": text,
                "input_ids": [self.vocab.get(char, 1) for char in text],
                "tags": [self.tag_to_id[tag] for tag in entities_to_bio_tags(text, entities)]}


def collate_char_ner(batch: list[dict]) -> dict:
    max_length = max(len(x["input_ids"]) for x in batch)
    input_ids = torch.zeros(len(batch), max_length, dtype=torch.long)
    tags = torch.zeros_like(input_ids)
    mask = torch.zeros_like(input_ids, dtype=torch.bool)
    for row, item in enumerate(batch):
        length = len(item["input_ids"])
        input_ids[row, :length] = torch.tensor(item["input_ids"])
        tags[row, :length] = torch.tensor(item["tags"])
        mask[row, :length] = True
    return {"ids": [x["id"] for x in batch], "texts": [x["text"] for x in batch],
            "input_ids": input_ids, "tags": tags, "mask": mask}


@dataclass(frozen=True)
class RelationExample:
    text: str
    subject_span: tuple[int, int]
    object_span: tuple[int, int]
    relation: str


def relation_examples(records: list[Record], negative_ratio: int = 1) -> list[RelationExample]:
    examples = []
    for record in records:
        positive = {(x.subject_span, x.object_span): x.predicate for x in record.triples}
        for (subject_span, object_span), relation in positive.items():
            examples.append(RelationExample(record.text, subject_span, object_span, relation))
        negatives = []
        for subject, obj in permutations(record.entities, 2):
            key = ((subject.start, subject.end), (obj.start, obj.end))
            if key not in positive:
                negatives.append(RelationExample(record.text, key[0], key[1], "NO_RELATION"))
        examples.extend(negatives[: len(positive) * negative_ratio])
    return examples


def insert_entity_markers(example: RelationExample) -> str:
    marks = [(example.subject_span[0], "[E1]"), (example.subject_span[1], "[/E1]"),
             (example.object_span[0], "[E2]"), (example.object_span[1], "[/E2]")]
    text = example.text
    for position, marker in sorted(marks, reverse=True):
        text = text[:position] + marker + text[position:]
    return text


def char_span_to_token_span(offsets: list[tuple[int, int]], span: tuple[int, int]) -> tuple[int, int] | None:
    covered = [i for i, (start, end) in enumerate(offsets) if end > start and start >= span[0] and end <= span[1]]
    return (covered[0], covered[-1]) if covered else None
