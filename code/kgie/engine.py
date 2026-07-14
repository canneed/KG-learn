from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .data import (CharNERDataset, RelationExample, build_tag_map, build_vocab,
                   collate_char_ner, insert_entity_markers, relation_examples)
from .metrics import (bio_tags_to_entities, exact_entity_metrics,
                      exact_triple_metrics, relation_classification_metrics)
from .models import (BERTCRF, BERTRelationClassifier, BiLSTMCRF, CasRel,
                     masked_binary_loss)
from .schema import Entity, Record, Triple, read_jsonl


def load_config(path: str | Path) -> dict:
    with Path(path).open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    config["_config_path"] = str(Path(path).resolve())
    return config


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def device_from_config(config: dict) -> torch.device:
    requested = config.get("training", {}).get("device", "auto")
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def _char_token_ids(tokenizer, text: str, max_length: int) -> list[int]:
    chars = list(text[: max_length - 2])
    ids = tokenizer.convert_tokens_to_ids(chars)
    ids = [tokenizer.unk_token_id if x is None else x for x in ids]
    return [tokenizer.cls_token_id, *ids, tokenizer.sep_token_id]


class TransformerNERDataset(Dataset):
    def __init__(self, records: list[Record], tokenizer, tag_to_id: dict[str, int], max_length: int):
        self.records, self.tokenizer, self.tag_to_id, self.max_length = records, tokenizer, tag_to_id, max_length

    def __len__(self): return len(self.records)

    def __getitem__(self, index):
        from .metrics import entities_to_bio_tags
        record = self.records[index]
        text = record.text[: self.max_length - 2]
        entities = [x for x in record.entities if x.end <= len(text)]
        tags = ["O", *entities_to_bio_tags(text, entities), "O"]
        return {"text": text, "input_ids": _char_token_ids(self.tokenizer, text, self.max_length),
                "tags": [self.tag_to_id[x] for x in tags]}


def _pad_sequences(items: list[list[int]], value: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    width = max(map(len, items))
    output = torch.full((len(items), width), value, dtype=torch.long)
    mask = torch.zeros_like(output, dtype=torch.bool)
    for row, values in enumerate(items):
        output[row, :len(values)] = torch.tensor(values)
        mask[row, :len(values)] = True
    return output, mask


def collate_transformer_ner(batch: list[dict]) -> dict:
    ids, mask = _pad_sequences([x["input_ids"] for x in batch])
    tags, _ = _pad_sequences([x["tags"] for x in batch])
    return {"texts": [x["text"] for x in batch], "input_ids": ids,
            "attention_mask": mask, "tags": tags}


class RelationDataset(Dataset):
    def __init__(self, examples: list[RelationExample], tokenizer, relation_to_id: dict[str, int], max_length: int):
        self.examples, self.tokenizer, self.relation_to_id, self.max_length = examples, tokenizer, relation_to_id, max_length

    def __len__(self): return len(self.examples)

    def __getitem__(self, index):
        example = self.examples[index]
        marked = insert_entity_markers(example).replace("[E1]", "[unused1]").replace("[/E1]", "[unused2]").replace("[E2]", "[unused3]").replace("[/E2]", "[unused4]")
        encoded = self.tokenizer(marked, truncation=True, max_length=self.max_length)
        return {"input_ids": encoded["input_ids"], "label": self.relation_to_id[example.relation]}


def collate_relation(batch: list[dict]) -> dict:
    ids, mask = _pad_sequences([x["input_ids"] for x in batch])
    return {"input_ids": ids, "attention_mask": mask,
            "labels": torch.tensor([x["label"] for x in batch])}


class CasRelDataset(Dataset):
    def __init__(self, records: list[Record], tokenizer, relation_to_id: dict[str, int], max_length: int):
        self.records, self.tokenizer, self.relation_to_id, self.max_length = records, tokenizer, relation_to_id, max_length

    def __len__(self): return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        text = record.text[: self.max_length - 2]
        triples = [x for x in record.triples if x.subject_span[1] <= len(text) and x.object_span[1] <= len(text)]
        subject_targets = torch.zeros(len(text) + 2, 2)
        subjects = sorted({x.subject_span for x in triples})
        for start, end in subjects:
            subject_targets[start + 1, 0] = 1
            subject_targets[end, 1] = 1
        selected = subjects[0] if subjects else (0, 1)
        object_targets = torch.zeros(len(text) + 2, len(self.relation_to_id), 2)
        for triple in triples:
            if triple.subject_span == selected:
                relation = self.relation_to_id[triple.predicate]
                object_targets[triple.object_span[0] + 1, relation, 0] = 1
                object_targets[triple.object_span[1], relation, 1] = 1
        return {"input_ids": _char_token_ids(self.tokenizer, text, self.max_length),
                "subject_targets": subject_targets, "subject_span": [selected[0] + 1, selected[1]],
                "object_targets": object_targets, "text": text, "record": record}


def collate_casrel(batch: list[dict]) -> dict:
    ids, mask = _pad_sequences([x["input_ids"] for x in batch])
    width, relations = ids.size(1), batch[0]["object_targets"].size(1)
    subjects = torch.zeros(len(batch), width, 2)
    objects = torch.zeros(len(batch), width, relations, 2)
    for row, item in enumerate(batch):
        length = len(item["input_ids"])
        subjects[row, :length] = item["subject_targets"]
        objects[row, :length] = item["object_targets"]
    return {"input_ids": ids, "attention_mask": mask, "subject_targets": subjects,
            "subject_span": torch.tensor([x["subject_span"] for x in batch]),
            "object_targets": objects, "texts": [x["text"] for x in batch],
            "records": [x["record"] for x in batch]}


def _make_model_and_data(config: dict, checkpoint: dict | None = None):
    from transformers import AutoTokenizer
    model_cfg, data_cfg = config["model"], config["data"]
    train_records = read_jsonl(data_cfg["train"])
    dev_records = read_jsonl(data_cfg.get("dev", data_cfg["train"]))
    model_type = model_cfg["type"]
    max_length = int(data_cfg.get("max_length", 128))
    metadata: dict[str, Any] = {} if checkpoint is None else checkpoint["metadata"]
    if model_type == "bilstm_crf":
        vocab = metadata.get("vocab") or build_vocab(train_records)
        tag_to_id = metadata.get("tag_to_id") or build_tag_map(train_records)
        metadata.update(vocab=vocab, tag_to_id=tag_to_id)
        model = BiLSTMCRF(len(vocab), len(tag_to_id), model_cfg.get("embedding_dim", 128), model_cfg.get("hidden_dim", 256))
        train_ds = CharNERDataset(train_records, vocab, tag_to_id, max_length)
        dev_ds = CharNERDataset(dev_records, vocab, tag_to_id, max_length)
        collate = collate_char_ner
    elif model_type == "bert_crf":
        tokenizer = AutoTokenizer.from_pretrained(model_cfg["pretrained_model"])
        tag_to_id = metadata.get("tag_to_id") or build_tag_map(train_records)
        metadata["tag_to_id"] = tag_to_id
        model = BERTCRF(model_cfg["pretrained_model"], len(tag_to_id))
        train_ds = TransformerNERDataset(train_records, tokenizer, tag_to_id, max_length)
        dev_ds = TransformerNERDataset(dev_records, tokenizer, tag_to_id, max_length)
        collate = collate_transformer_ner
    elif model_type == "relation_classifier":
        tokenizer = AutoTokenizer.from_pretrained(model_cfg["pretrained_model"])
        relations = sorted({x.predicate for r in train_records for x in r.triples})
        relation_to_id = metadata.get("relation_to_id") or {x: i for i, x in enumerate(["NO_RELATION", *relations])}
        metadata["relation_to_id"] = relation_to_id
        model = BERTRelationClassifier(model_cfg["pretrained_model"], len(relation_to_id))
        train_ds = RelationDataset(relation_examples(train_records), tokenizer, relation_to_id, max_length)
        dev_ds = RelationDataset(relation_examples(dev_records), tokenizer, relation_to_id, max_length)
        collate = collate_relation
    elif model_type == "casrel":
        tokenizer = AutoTokenizer.from_pretrained(model_cfg["pretrained_model"])
        relations = sorted({x.predicate for r in train_records for x in r.triples})
        relation_to_id = metadata.get("relation_to_id") or {x: i for i, x in enumerate(relations)}
        metadata["relation_to_id"] = relation_to_id
        model = CasRel(model_cfg["pretrained_model"], len(relation_to_id))
        train_ds = CasRelDataset(train_records, tokenizer, relation_to_id, max_length)
        dev_ds = CasRelDataset(dev_records, tokenizer, relation_to_id, max_length)
        collate = collate_casrel
    else:
        raise ValueError(f"unknown model type: {model_type}")
    if checkpoint:
        model.load_state_dict(checkpoint["model_state"])
    return model, train_ds, dev_ds, collate, metadata


def _batch_loss(model, batch: dict, model_type: str, device: torch.device) -> torch.Tensor:
    batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
    if model_type == "bilstm_crf":
        return model(batch["input_ids"], batch["mask"], batch["tags"])
    if model_type == "bert_crf":
        return model(batch["input_ids"], batch["attention_mask"], batch["tags"])
    if model_type == "relation_classifier":
        return nn.functional.cross_entropy(model(batch["input_ids"], batch["attention_mask"]), batch["labels"])
    output = model(batch["input_ids"], batch["attention_mask"], batch["subject_span"])
    return (masked_binary_loss(output["subject_logits"], batch["subject_targets"], batch["attention_mask"])
            + masked_binary_loss(output["object_logits"], batch["object_targets"], batch["attention_mask"]))


def train(config: dict) -> Path:
    seed = int(config.get("seed", 42)); set_seed(seed)
    device = device_from_config(config)
    model, train_ds, dev_ds, collate, metadata = _make_model_and_data(config)
    model.to(device)
    cfg = config["training"]
    loader = DataLoader(train_ds, batch_size=cfg.get("batch_size", 4), shuffle=True, collate_fn=collate)
    dev_loader = DataLoader(dev_ds, batch_size=cfg.get("batch_size", 4), collate_fn=collate)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg.get("learning_rate", 2e-5)))
    accumulation = int(cfg.get("gradient_accumulation", 1))
    use_amp = bool(cfg.get("mixed_precision", True) and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    output_dir = Path(cfg["output_dir"]); output_dir.mkdir(parents=True, exist_ok=True)
    history, best = [], float("inf")
    for epoch in range(1, int(cfg.get("epochs", 3)) + 1):
        model.train(); optimizer.zero_grad(); total = 0.0
        for step, batch in enumerate(loader, 1):
            with torch.amp.autocast("cuda", enabled=use_amp):
                loss = _batch_loss(model, batch, config["model"]["type"], device) / accumulation
            scaler.scale(loss).backward(); total += float(loss) * accumulation
            if step % accumulation == 0 or step == len(loader):
                scaler.step(optimizer); scaler.update(); optimizer.zero_grad()
        model.eval(); dev_loss = 0.0
        with torch.no_grad():
            for batch in dev_loader:
                dev_loss += float(_batch_loss(model, batch, config["model"]["type"], device))
        row = {"epoch": epoch, "train_loss": total / max(len(loader), 1), "dev_loss": dev_loss / max(len(dev_loader), 1)}
        history.append(row); print(json.dumps(row, ensure_ascii=False))
        if row["dev_loss"] < best:
            best = row["dev_loss"]
            torch.save({"model_state": model.state_dict(), "metadata": metadata,
                        "config": config, "seed": seed}, output_dir / "best.pt")
    (output_dir / "history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
    return output_dir / "best.pt"


def _decode_ner(model, loader, model_type: str, metadata: dict, device: torch.device):
    id_to_tag = {v: k for k, v in metadata["tag_to_id"].items()}
    predictions, texts = [], []
    with torch.no_grad():
        for batch in loader:
            ids = batch["input_ids"].to(device)
            mask_name = "mask" if model_type == "bilstm_crf" else "attention_mask"
            paths = model(ids, batch[mask_name].to(device))
            for text, path in zip(batch["texts"], paths):
                if model_type == "bert_crf": path = path[1:1 + len(text)]
                predictions.append(bio_tags_to_entities(text, [id_to_tag[x] for x in path[:len(text)]]))
                texts.append(text)
    return texts, predictions


def evaluate(config: dict, checkpoint_path: str | Path) -> dict:
    device = device_from_config(config)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model, _, dev_ds, collate, metadata = _make_model_and_data(config, checkpoint)
    model.to(device).eval()
    loader = DataLoader(dev_ds, batch_size=config["training"].get("batch_size", 4), collate_fn=collate)
    model_type = config["model"]["type"]
    if model_type in {"bilstm_crf", "bert_crf"}:
        _, predictions = _decode_ner(model, loader, model_type, metadata, device)
        result = exact_entity_metrics(predictions, [x.entities for x in dev_ds.records])
    elif model_type == "relation_classifier":
        predictions, references = [], []
        with torch.no_grad():
            for batch in loader:
                logits = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
                predictions.extend(logits.argmax(1).cpu().tolist())
                references.extend(batch["labels"].tolist())
        result = relation_classification_metrics(predictions, references,
                                                 len(metadata["relation_to_id"]),
                                                 metadata["relation_to_id"]["NO_RELATION"])
    else:
        predictions = [predict_casrel_record(model, record.text, metadata, config, device) for record in dev_ds.records]
        result = exact_triple_metrics(predictions, [x.triples for x in dev_ds.records])
    print(json.dumps(result, ensure_ascii=False, indent=2)); return result


def _pair_positions(heads: list[int], tails: list[int]) -> list[tuple[int, int]]:
    pairs = []
    for head in heads:
        tail = next((x for x in tails if x >= head), None)
        if tail is not None: pairs.append((head, tail))
    return pairs


@torch.no_grad()
def predict_casrel_record(model, text: str, metadata: dict, config: dict, device: torch.device) -> list[Triple]:
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(config["model"]["pretrained_model"])
    text = text[: int(config["data"].get("max_length", 128)) - 2]
    ids = torch.tensor([_char_token_ids(tokenizer, text, len(text) + 2)], device=device)
    mask = torch.ones_like(ids, dtype=torch.bool)
    hidden = model.encode(ids, mask); subject_prob = model.subject_tagger(hidden).sigmoid()[0]
    threshold = float(config.get("prediction", {}).get("threshold", 0.5))
    subjects = _pair_positions(torch.where(subject_prob[:, 0] > threshold)[0].tolist(), torch.where(subject_prob[:, 1] > threshold)[0].tolist())
    id_to_relation = {v: k for k, v in metadata["relation_to_id"].items()}
    triples = []
    for subject in subjects:
        conditioned = model.condition_on_subject(hidden, torch.tensor([subject], device=device))
        logits = model.object_tagger(conditioned).view(1, ids.size(1), len(id_to_relation), 2).sigmoid()[0]
        for relation_id, relation in id_to_relation.items():
            objects = _pair_positions(torch.where(logits[:, relation_id, 0] > threshold)[0].tolist(), torch.where(logits[:, relation_id, 1] > threshold)[0].tolist())
            for obj in objects:
                s, o = (subject[0] - 1, subject[1]), (obj[0] - 1, obj[1])
                if 0 <= s[0] < s[1] <= len(text) and 0 <= o[0] < o[1] <= len(text):
                    triples.append(Triple(text[s[0]:s[1]], relation, text[o[0]:o[1]], s, o))
    return sorted(set(triples))


def predict(config: dict, checkpoint_path: str | Path, text: str) -> dict:
    if not text: return {"text": "", "entities": [], "triples": []}
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model, _, _, _, metadata = _make_model_and_data(config, checkpoint)
    device = device_from_config(config); model.to(device).eval()
    model_type = config["model"]["type"]
    if model_type == "casrel":
        triples = predict_casrel_record(model, text, metadata, config, device)
        entities = sorted({Entity(*x.subject_span, x.subject, "SUBJECT") for x in triples} | {Entity(*x.object_span, x.object, "OBJECT") for x in triples})
    elif model_type in {"bilstm_crf", "bert_crf"}:
        from transformers import AutoTokenizer
        if model_type == "bilstm_crf":
            ds = CharNERDataset([Record("input", text)], metadata["vocab"], metadata["tag_to_id"], config["data"].get("max_length", 128)); collate = collate_char_ner
        else:
            tokenizer = AutoTokenizer.from_pretrained(config["model"]["pretrained_model"])
            ds = TransformerNERDataset([Record("input", text)], tokenizer, metadata["tag_to_id"], config["data"].get("max_length", 128)); collate = collate_transformer_ner
        _, preds = _decode_ner(model, DataLoader(ds, batch_size=1, collate_fn=collate), model_type, metadata, device)
        entities, triples = preds[0], []
    else:
        raise ValueError("relation_classifier prediction requires known entity spans; use the pipeline module")
    return Record("input", text, entities, triples).to_dict()
