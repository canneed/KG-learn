from __future__ import annotations

from itertools import permutations
from pathlib import Path

import torch

from .data import RelationExample, insert_entity_markers
from .engine import _make_model_and_data, device_from_config, predict
from .schema import Record, Triple


@torch.no_grad()
def predict_pipeline(text: str, ner_config: dict, ner_checkpoint: str | Path,
                     relation_config: dict, relation_checkpoint: str | Path) -> dict:
    """Run NER, enumerate ordered entity pairs, then classify their relations."""
    ner_output = predict(ner_config, ner_checkpoint, text)
    record = Record.from_dict(ner_output)
    if len(record.entities) < 2:
        return record.to_dict()
    checkpoint = torch.load(relation_checkpoint, map_location="cpu", weights_only=False)
    model, _, _, _, metadata = _make_model_and_data(relation_config, checkpoint)
    device = device_from_config(relation_config); model.to(device).eval()
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(relation_config["model"]["pretrained_model"])
    id_to_relation = {v: k for k, v in metadata["relation_to_id"].items()}
    triples = []
    for subject, obj in permutations(record.entities, 2):
        example = RelationExample(text, (subject.start, subject.end), (obj.start, obj.end), "NO_RELATION")
        marked = insert_entity_markers(example).replace("[E1]", "[unused1]").replace("[/E1]", "[unused2]").replace("[E2]", "[unused3]").replace("[/E2]", "[unused4]")
        encoded = tokenizer(marked, return_tensors="pt", truncation=True,
                            max_length=relation_config["data"].get("max_length", 128))
        encoded = {k: v.to(device) for k, v in encoded.items()}
        relation = id_to_relation[int(model(**encoded).argmax(1))]
        if relation != "NO_RELATION":
            triples.append(Triple(subject.text, relation, obj.text,
                                  (subject.start, subject.end), (obj.start, obj.end)))
    record.triples = sorted(set(triples))
    return record.to_dict()
