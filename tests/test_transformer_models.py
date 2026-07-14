import torch
from transformers import BertConfig, BertModel

from kgie.models import BERTCRF, BERTRelationClassifier, CasRel, masked_binary_loss


def tiny_bert(tmp_path):
    path = tmp_path / "tiny-bert"
    BertModel(BertConfig(vocab_size=32, hidden_size=16, num_hidden_layers=1,
                         num_attention_heads=2, intermediate_size=32)).save_pretrained(path)
    return str(path)


def test_transformer_model_shapes(tmp_path):
    path = tiny_bert(tmp_path)
    ids = torch.randint(0, 32, (2, 6)); mask = torch.ones_like(ids, dtype=torch.bool)
    tags = torch.zeros_like(ids)
    assert BERTCRF(path, 5)(ids, mask, tags).ndim == 0
    assert BERTRelationClassifier(path, 4)(ids, mask).shape == (2, 4)
    output = CasRel(path, 3)(ids, mask, torch.tensor([[1, 2], [2, 3]]))
    assert output["subject_logits"].shape == (2, 6, 2)
    assert output["object_logits"].shape == (2, 6, 3, 2)
    assert masked_binary_loss(output["object_logits"], torch.zeros_like(output["object_logits"]), mask).ndim == 0
