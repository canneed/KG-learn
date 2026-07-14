import itertools

import torch

from kgie.models import LinearChainCRF


def path_score(crf, emissions, path):
    score = crf.start_transitions[path[0]] + emissions[0, path[0]]
    for t in range(1, len(path)):
        score = score + crf.transitions[path[t - 1], path[t]] + emissions[t, path[t]]
    return score + crf.end_transitions[path[-1]]


def test_partition_and_viterbi_match_brute_force():
    torch.manual_seed(7)
    crf = LinearChainCRF(3)
    emissions = torch.randn(1, 3, 3)
    mask = torch.ones(1, 3, dtype=torch.bool)
    paths = list(itertools.product(range(3), repeat=3))
    scores = torch.stack([path_score(crf, emissions[0], p) for p in paths])
    assert torch.allclose(crf._log_partition(emissions, mask)[0], torch.logsumexp(scores, 0))
    assert tuple(crf.decode(emissions, mask)[0]) == paths[int(scores.argmax())]


def test_padding_does_not_change_decode_length():
    crf = LinearChainCRF(2)
    emissions = torch.randn(1, 5, 2)
    path = crf.decode(emissions, torch.tensor([[1, 1, 1, 0, 0]], dtype=torch.bool))[0]
    assert len(path) == 3
