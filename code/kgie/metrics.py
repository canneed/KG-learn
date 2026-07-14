from __future__ import annotations

from collections.abc import Iterable

from .schema import Entity, Triple


def prf(correct: int, predicted: int, gold: int) -> dict[str, float | int]:
    precision = correct / predicted if predicted else 0.0
    recall = correct / gold if gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1,
            "correct": correct, "predicted": predicted, "gold": gold}


def exact_entity_metrics(predictions: Iterable[Iterable[Entity]],
                         references: Iterable[Iterable[Entity]]) -> dict[str, float | int]:
    correct = predicted = gold = 0
    for pred, ref in zip(predictions, references, strict=True):
        pred_set = {(x.start, x.end, x.type) for x in pred}
        ref_set = {(x.start, x.end, x.type) for x in ref}
        correct += len(pred_set & ref_set)
        predicted += len(pred_set)
        gold += len(ref_set)
    return prf(correct, predicted, gold)


def exact_triple_metrics(predictions: Iterable[Iterable[Triple]],
                         references: Iterable[Iterable[Triple]]) -> dict[str, float | int]:
    correct = predicted = gold = 0
    for pred, ref in zip(predictions, references, strict=True):
        pred_set = {(x.subject_span, x.predicate, x.object_span) for x in pred}
        ref_set = {(x.subject_span, x.predicate, x.object_span) for x in ref}
        correct += len(pred_set & ref_set)
        predicted += len(pred_set)
        gold += len(ref_set)
    return prf(correct, predicted, gold)


def relation_classification_metrics(predictions: list[int], references: list[int],
                                    num_classes: int, no_relation_id: int = 0) -> dict:
    if len(predictions) != len(references):
        raise ValueError("prediction/reference length mismatch")
    classes = [x for x in range(num_classes) if x != no_relation_id]
    per_class = []
    total_tp = total_fp = total_fn = 0
    for label in classes:
        tp = sum(p == label and y == label for p, y in zip(predictions, references))
        fp = sum(p == label and y != label for p, y in zip(predictions, references))
        fn = sum(p != label and y == label for p, y in zip(predictions, references))
        score = prf(tp, tp + fp, tp + fn)
        per_class.append(score)
        total_tp += tp; total_fp += fp; total_fn += fn
    micro = prf(total_tp, total_tp + total_fp, total_tp + total_fn)
    macro_f1 = sum(x["f1"] for x in per_class) / len(per_class) if per_class else 0.0
    accuracy = sum(p == y for p, y in zip(predictions, references)) / len(references) if references else 0.0
    return {"accuracy": accuracy, "micro_precision": micro["precision"],
            "micro_recall": micro["recall"], "micro_f1": micro["f1"],
            "macro_f1": macro_f1, "samples": len(references)}


def bio_tags_to_entities(text: str, tags: list[str]) -> list[Entity]:
    """Decode BIO tags defensively; an illegal I-X starts a new X entity."""
    if len(text) != len(tags):
        raise ValueError(f"text length {len(text)} != tag length {len(tags)}")
    entities: list[Entity] = []
    start: int | None = None
    current_type: str | None = None

    def close(end: int) -> None:
        nonlocal start, current_type
        if start is not None and current_type is not None:
            entities.append(Entity(start, end, text[start:end], current_type))
        start = current_type = None

    for index, tag in enumerate(tags):
        if tag == "O":
            close(index)
            continue
        if "-" not in tag or tag[0] not in {"B", "I"}:
            raise ValueError(f"invalid BIO tag: {tag!r}")
        prefix, entity_type = tag.split("-", 1)
        if prefix == "B" or current_type != entity_type:
            close(index)
            start, current_type = index, entity_type
    close(len(text))
    return entities


def entities_to_bio_tags(text: str, entities: Iterable[Entity]) -> list[str]:
    tags = ["O"] * len(text)
    for entity in sorted(entities):
        if any(tag != "O" for tag in tags[entity.start:entity.end]):
            raise ValueError("overlapping entities cannot be represented by BIO tags")
        tags[entity.start] = f"B-{entity.type}"
        for index in range(entity.start + 1, entity.end):
            tags[index] = f"I-{entity.type}"
    return tags
