from functools import lru_cache
from io import BytesIO
import torch
import numpy as np
from torch import nn
from assets import SOURCES, fetch
from lab import cifar, SmallCNN, TinyMLP
from .protocol import require, ARCHS, ROOT, load


class ResidualCNN(SmallCNN):
    def forward(self, x):
        h = self.fc[:4](x)
        return self.fc[5:](self.fc[4](h) + h)


def build(arch, dataset, seed):
    require(arch in ARCHS and dataset in (10, 100), "Unsupported model or dataset")
    torch.manual_seed(seed)
    body = {"cnn": SmallCNN, "mlp": TinyMLP, "res": ResidualCNN}[arch]()
    body.fc[-1] = nn.Identity()
    return nn.Sequential(body, nn.Linear(32, dataset))


def images100(train, device):
    import pyarrow.parquet as pq
    from PIL import Image

    SOURCES["cifar100"] = load(ROOT / "thetabench/cifar100.json")
    split = "train" if train else "test"
    path = fetch("cifar100", f"cifar100/{split}-00000-of-00001.parquet")
    table = pq.read_table(path)
    n = 50000 if train else 10000
    require(len(table) == n, "Wrong CIFAR-100 length")
    arr = np.empty((n, 32, 32, 3), dtype=np.uint8)
    for i, row in enumerate(table["img"]):
        with Image.open(BytesIO(row["bytes"].as_py())) as im:
            arr[i] = np.asarray(im.convert("RGB"))
    y = torch.tensor(table["fine_label"].to_pylist(), device=device)
    require(set(y.cpu().tolist()) == set(range(100)), "Expected fine labels")
    x = torch.from_numpy(arr).float().div_(255)
    x.sub_(torch.tensor([0.4914, 0.4822, 0.4465])).div_(torch.tensor([0.247, 0.2435, 0.2616]))
    x = x.permute(0, 3, 1, 2).to(device)
    return ((x[:45833], y[:45833]), (x[45833:], y[45833:])) if train else (x, y)


@lru_cache(1)
def training(dataset, device):
    return (
        cifar(True, "parquet", device, validation=True)
        if dataset == 10
        else images100(True, device)
    )


def freeze(weights):
    return {k: v.detach().cpu().clone() for k, v in weights.items()}
