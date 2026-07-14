import pytest

from kgie.metrics import (bio_tags_to_entities, entities_to_bio_tags,
                          exact_entity_metrics, exact_triple_metrics,
                          relation_classification_metrics)
from kgie.schema import Entity, Record, Triple


def test_record_validates_half_open_spans():
    Record("1", "马云", [Entity(0, 2, "马云", "人物")]).validate()
    with pytest.raises(ValueError):
        Record("1", "马云", [Entity(0, 1, "马云", "人物")]).validate()


def test_sentence_final_entity_is_closed():
    assert bio_tags_to_entities("去北京", ["O", "B-地点", "I-地点"]) == [Entity(1, 3, "北京", "地点")]


def test_illegal_i_starts_new_entity():
    assert bio_tags_to_entities("甲乙", ["B-人物", "I-地点"]) == [
        Entity(0, 1, "甲", "人物"), Entity(1, 2, "乙", "地点")]


def test_bio_rejects_overlap():
    with pytest.raises(ValueError):
        entities_to_bio_tags("甲乙丙", [Entity(0, 2, "甲乙", "A"), Entity(1, 3, "乙丙", "B")])


def test_entity_metric_is_span_and_type_exact():
    gold = [[Entity(0, 2, "北京", "地点")]]
    pred = [[Entity(0, 2, "北京", "组织")]]
    assert exact_entity_metrics(pred, gold)["f1"] == 0


def test_triple_metric_handles_overlapping_triples():
    a = Triple("甲", "创立", "乙", (0, 1), (2, 3))
    b = Triple("甲", "管理", "乙", (0, 1), (2, 3))
    result = exact_triple_metrics([[a, b]], [[a, b]])
    assert result["f1"] == 1 and result["correct"] == 2


def test_relation_metrics_exclude_no_relation_from_f1():
    result = relation_classification_metrics([0, 1, 2], [0, 1, 1], num_classes=3)
    assert result["accuracy"] == pytest.approx(2 / 3)
    assert result["micro_f1"] == pytest.approx(0.5)
