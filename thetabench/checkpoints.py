from lab import cifar
from .engine import images100


def heldout(dataset, device):
    return cifar(False, "parquet", device) if dataset == 10 else images100(False, device)
