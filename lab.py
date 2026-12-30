from io import BytesIO
import numpy as np
import torch
from torch import nn
from assets import DATA, fetch


class SmallCNN(nn.Module):
    theta_tokens = 126

    def __init__(self):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2),
            nn.ReLU(),
            nn.Conv2d(16, 32, 3, padding="same"),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding="same"),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(32, 10),
        )

    def forward(self, x):
        return self.fc(x)


class TinyMLP(nn.Module):
    """A parameter-matched nonconvolutional classifier for CIFAR-10."""

    theta_tokens = 109

    def __init__(self):
        super().__init__()
        self.pool = nn.Sequential(nn.AvgPool2d(4), nn.Flatten())
        # These names and shapes have exact LAPE entries in the released checkpoint.
        # Keep the same final classifier key as SmallCNN.
        self.output_projection = nn.Linear(3 * 8 * 8, 64)
        self.head = nn.Sequential(nn.Linear(64, 32), nn.ReLU())
        self.fc = nn.Sequential()
        self.fc.add_module("8", nn.Linear(32, 10))

    def forward(self, x):
        features = self.output_projection(self.pool(x)).relu()
        return self.fc(self.head(features))


def cifar(train, source, device, *, validation=False):
    if source == "parquet":
        import pyarrow.parquet as pq
        from PIL import Image

        split = "train" if train else "test"
        path = fetch("cifar10", f"plain_text/{split}-00000-of-00001.parquet")
        table = pq.read_table(path)
        images = np.empty((len(table), 32, 32, 3), dtype=np.uint8)
        for i, row in enumerate(table["img"]):
            with Image.open(BytesIO(row["bytes"].as_py())) as img:
                images[i] = np.asarray(img.convert("RGB"))
        labels = table["label"].to_pylist()
    else:
        from torchvision.datasets import CIFAR10

        dataset = CIFAR10(str(DATA), train=train, download=True)
        images, labels = dataset.data, dataset.targets
    if len(labels) != (50000 if train else 10000):
        raise ValueError("Incomplete CIFAR-10 split")
    if train:
        # Same floor division as in the official training notebook, 45,833 samples.
        stop = -len(labels) // 12
        if not validation:
            images, labels = images[:stop], labels[:stop]
    x = torch.from_numpy(images).float().div_(255)
    x.sub_(torch.tensor([0.4914, 0.4822, 0.4465])).div_(torch.tensor([0.2470, 0.2435, 0.2616]))
    x, y = x.permute(0, 3, 1, 2).to(device), torch.tensor(labels, device=device)
    if train and validation:
        return (x[:stop], y[:stop]), (x[stop:], y[stop:])
    return x, y


@torch.no_grad()
def accuracy(forward, data, batch):
    x, y = data
    # The classifier emits just ten floats per image. Reduce once on the device.
    logits = torch.cat([forward(chunk) for chunk in x.split(batch)])
    correct = (logits.argmax(-1) == y).sum()
    return 100 * correct.item() / len(y)
