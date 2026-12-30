from torch import nn
from ..engine import build


class MaxPool(nn.Module):
    def forward(self, x):
        return x.amax(dim=(-1, -2), keepdim=True)


def model(c, device):
    arch = c["arch"]
    net = build("cnn" if arch == "pool" else arch, c["dataset"], c["seed"])
    if arch == "pool":
        net[0].fc[6] = MaxPool()
    return net.to(device)
