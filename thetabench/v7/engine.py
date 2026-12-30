import hashlib
import torch


def setup(device):
    torch.set_num_threads(1 if device == "cpu" else 4)
    torch.backends.mha.set_fastpath_enabled(False)

def digest(weights):
    h = hashlib.sha256()
    for k, v in weights.items():
        h.update(k.encode())
        h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()
