"""A tiny, fully offline Week-1 classification training loop."""
import random
import sys
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).parent))
from kgie.models import MeanPoolClassifier


def main() -> None:
    samples = [("马云创立公司", 0), ("华为发布手机", 0), ("李白写下诗歌", 1), ("鲁迅创作小说", 1)]
    chars = sorted(set("".join(text for text, _ in samples)))
    vocab = {char: index + 2 for index, char in enumerate(chars)}
    torch.manual_seed(42); random.seed(42)
    model = MeanPoolClassifier(len(vocab) + 2, 2, 16)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.03)
    width = max(len(text) for text, _ in samples)
    ids = torch.zeros(len(samples), width, dtype=torch.long); mask = torch.zeros_like(ids, dtype=torch.float)
    for row, (text, _) in enumerate(samples):
        ids[row, :len(text)] = torch.tensor([vocab[x] for x in text]); mask[row, :len(text)] = 1
    labels = torch.tensor([label for _, label in samples])
    for epoch in range(60):
        loss = nn.functional.cross_entropy(model(ids, mask), labels)
        optimizer.zero_grad(); loss.backward(); optimizer.step()
    accuracy = float((model(ids, mask).argmax(1) == labels).float().mean())
    print(f"final_loss={float(loss):.4f} training_accuracy={accuracy:.2f}")


if __name__ == "__main__":
    main()
