from kgie.data import relation_examples
from kgie.schema import Entity, Record, Triple


def test_relation_examples_include_positive_and_negative():
    record = Record("1", "甲爱乙见丙", [Entity(0, 1, "甲", "人"), Entity(2, 3, "乙", "人"), Entity(4, 5, "丙", "人")],
                    [Triple("甲", "喜欢", "乙", (0, 1), (2, 3))])
    examples = relation_examples([record], negative_ratio=1)
    assert {x.relation for x in examples} == {"喜欢", "NO_RELATION"}
