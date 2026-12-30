import torch


def setup(device):
    torch.set_num_threads(1 if device == "cpu" else 4)
    torch.backends.mha.set_fastpath_enabled(False)
