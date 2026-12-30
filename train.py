import torch


def batches(n, batch, seed, device, offset=0):
    # MPS uses CPU randperm so both Mac backends see the same batches.
    rng_device = "cuda" if device == "cuda" else "cpu"
    generator = torch.Generator(device=rng_device).manual_seed(seed)
    if batch > n:
        raise ValueError("Batch larger than training split")
    epochs, start = divmod(offset, n // batch)
    # Only this generator determines the order. Replay one permutation per epoch.
    for _ in range(epochs):
        torch.randperm(n, generator=generator, device=rng_device)
    while True:
        order = torch.randperm(n, generator=generator, device=rng_device).to(device)
        for i in range(start * batch, n - batch + 1, batch):
            yield order[i : i + batch]
        start = 0
