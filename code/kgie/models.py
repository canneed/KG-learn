from __future__ import annotations

import torch
from torch import Tensor, nn


class LinearChainCRF(nn.Module):
    """First-order CRF. Emissions are [B,T,C], mask is [B,T]."""

    def __init__(self, num_tags: int):
        super().__init__()
        self.num_tags = num_tags
        self.transitions = nn.Parameter(torch.empty(num_tags, num_tags))  # from, to
        self.start_transitions = nn.Parameter(torch.empty(num_tags))
        self.end_transitions = nn.Parameter(torch.empty(num_tags))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.uniform_(self.transitions, -0.1, 0.1)
        nn.init.uniform_(self.start_transitions, -0.1, 0.1)
        nn.init.uniform_(self.end_transitions, -0.1, 0.1)

    def forward(self, emissions: Tensor, tags: Tensor, mask: Tensor) -> Tensor:
        if not mask[:, 0].all():
            raise ValueError("every sequence must contain at least one valid token")
        numerator = self._gold_score(emissions, tags, mask.bool())
        denominator = self._log_partition(emissions, mask.bool())
        return (denominator - numerator).mean()

    def _gold_score(self, emissions: Tensor, tags: Tensor, mask: Tensor) -> Tensor:
        batch = torch.arange(emissions.size(0), device=emissions.device)
        score = self.start_transitions[tags[:, 0]] + emissions[batch, 0, tags[:, 0]]
        for time in range(1, emissions.size(1)):
            active = mask[:, time]
            step = self.transitions[tags[:, time - 1], tags[:, time]]
            step = step + emissions[batch, time, tags[:, time]]
            score = score + step * active
        lengths = mask.long().sum(1) - 1
        last_tags = tags.gather(1, lengths.unsqueeze(1)).squeeze(1)
        return score + self.end_transitions[last_tags]

    def _log_partition(self, emissions: Tensor, mask: Tensor) -> Tensor:
        score = self.start_transitions + emissions[:, 0]
        for time in range(1, emissions.size(1)):
            candidates = score.unsqueeze(2) + self.transitions.unsqueeze(0)
            next_score = torch.logsumexp(candidates, dim=1) + emissions[:, time]
            score = torch.where(mask[:, time].unsqueeze(1), next_score, score)
        return torch.logsumexp(score + self.end_transitions, dim=1)

    @torch.no_grad()
    def decode(self, emissions: Tensor, mask: Tensor) -> list[list[int]]:
        score = self.start_transitions + emissions[:, 0]
        history: list[Tensor] = []
        for time in range(1, emissions.size(1)):
            candidates = score.unsqueeze(2) + self.transitions.unsqueeze(0)
            next_score, indices = candidates.max(dim=1)
            next_score = next_score + emissions[:, time]
            score = torch.where(mask[:, time].unsqueeze(1), next_score, score)
            history.append(indices)
        score = score + self.end_transitions
        best_last = score.argmax(dim=1)
        paths = []
        for row in range(emissions.size(0)):
            length = int(mask[row].sum())
            tag = int(best_last[row])
            path = [tag]
            for indices in reversed(history[: length - 1]):
                tag = int(indices[row, tag])
                path.append(tag)
            paths.append(list(reversed(path)))
        return paths


class MeanPoolClassifier(nn.Module):
    def __init__(self, vocab_size: int, num_classes: int, embedding_dim: int = 128):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.classifier = nn.Linear(embedding_dim, num_classes)

    def forward(self, input_ids: Tensor, mask: Tensor) -> Tensor:
        hidden = self.embedding(input_ids)
        pooled = (hidden * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
        return self.classifier(pooled)


class BiLSTMCRF(nn.Module):
    def __init__(self, vocab_size: int, num_tags: int, embedding_dim: int = 128,
                 hidden_dim: int = 256, dropout: float = 0.2):
        super().__init__()
        if hidden_dim % 2:
            raise ValueError("hidden_dim must be even for a bidirectional LSTM")
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim // 2, batch_first=True,
                            bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.projection = nn.Linear(hidden_dim, num_tags)
        self.crf = LinearChainCRF(num_tags)

    def emissions(self, input_ids: Tensor) -> Tensor:
        hidden, _ = self.lstm(self.embedding(input_ids))
        return self.projection(self.dropout(hidden))

    def forward(self, input_ids: Tensor, mask: Tensor, tags: Tensor | None = None):
        emissions = self.emissions(input_ids)
        if tags is not None:
            return self.crf(emissions, tags, mask)
        return self.crf.decode(emissions, mask)


class BERTCRF(nn.Module):
    def __init__(self, model_name: str, num_tags: int):
        super().__init__()
        from transformers import AutoModel
        self.encoder = AutoModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(self.encoder.config.hidden_dropout_prob)
        self.projection = nn.Linear(self.encoder.config.hidden_size, num_tags)
        self.crf = LinearChainCRF(num_tags)

    def forward(self, input_ids: Tensor, attention_mask: Tensor,
                tags: Tensor | None = None, token_type_ids: Tensor | None = None):
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask,
                              token_type_ids=token_type_ids).last_hidden_state
        emissions = self.projection(self.dropout(hidden))
        if tags is not None:
            return self.crf(emissions, tags, attention_mask.bool())
        return self.crf.decode(emissions, attention_mask.bool())


class BERTRelationClassifier(nn.Module):
    def __init__(self, model_name: str, num_relations: int):
        super().__init__()
        from transformers import AutoModel
        self.encoder = AutoModel.from_pretrained(model_name)
        self.classifier = nn.Linear(self.encoder.config.hidden_size, num_relations)

    def forward(self, input_ids: Tensor, attention_mask: Tensor,
                token_type_ids: Tensor | None = None) -> Tensor:
        output = self.encoder(input_ids=input_ids, attention_mask=attention_mask,
                              token_type_ids=token_type_ids)
        return self.classifier(output.last_hidden_state[:, 0])


class CasRel(nn.Module):
    """Cascade binary tagger: subject heads/tails then relation-specific objects."""

    def __init__(self, model_name: str, num_relations: int):
        super().__init__()
        from transformers import AutoModel
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden = self.encoder.config.hidden_size
        self.subject_tagger = nn.Linear(hidden, 2)
        self.object_tagger = nn.Linear(hidden, num_relations * 2)
        self.num_relations = num_relations

    def encode(self, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
        return self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state

    def condition_on_subject(self, hidden: Tensor, subject_span: Tensor) -> Tensor:
        batch = torch.arange(hidden.size(0), device=hidden.device)
        subject = (hidden[batch, subject_span[:, 0]] + hidden[batch, subject_span[:, 1]]) / 2
        return hidden + subject.unsqueeze(1)

    def forward(self, input_ids: Tensor, attention_mask: Tensor,
                subject_span: Tensor | None = None) -> dict[str, Tensor]:
        hidden = self.encode(input_ids, attention_mask)
        output = {"subject_logits": self.subject_tagger(hidden)}
        if subject_span is not None:
            conditioned = self.condition_on_subject(hidden, subject_span)
            shape = (*conditioned.shape[:2], self.num_relations, 2)
            output["object_logits"] = self.object_tagger(conditioned).view(shape)
        return output


def masked_binary_loss(logits: Tensor, targets: Tensor, mask: Tensor) -> Tensor:
    loss = nn.functional.binary_cross_entropy_with_logits(logits, targets.float(), reduction="none")
    while mask.ndim < loss.ndim:
        mask = mask.unsqueeze(-1)
    mask = mask.expand_as(loss)
    return (loss * mask).sum() / mask.sum().clamp_min(1)
