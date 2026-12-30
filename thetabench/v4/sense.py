import torch
from ..v3.observe import blocks


def displacement(before, after):
    pairs = list(zip(blocks(before), blocks(after), strict=True))
    return [float(torch.cosine_similarity(a, b, 0)) for a, b in pairs] + [
        float((a - b).norm() / max(1e-12, float(a.norm()))) for a, b in pairs
    ]
