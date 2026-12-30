from torch import nn
from ..v2.rollout import model as original


def model(c, device):
    net = original({**c, "arch": "cnn" if c["arch"] == "gelu" else c["arch"]}, device)
    if c["arch"] == "gelu":
        for i in (1, 3, 5):
            net[0].fc[i] = nn.GELU()
    return net
