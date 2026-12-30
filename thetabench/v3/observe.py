import torch
import math

NPROBE = 256


def blocks(state):
    return tuple(
        torch.cat([v.flatten() for k, v in state.items() if k.startswith(prefix)]).double()
        for prefix in ("0.", "1.")
    )


@torch.no_grad()
def probe(net, state, train):
    net.load_state_dict(state)
    net.eval()
    h = net[0](train[0][:NPROBE]).cpu().double()
    y = train[1][:NPROBE].cpu()
    # Summing products in sorted channel order makes equivalent logits identical.
    products = h[:, None, :] * state["1.weight"].double()[None, :, :]
    logits = products.sort(-1).values.sum(-1) + state["1.bias"].double()
    logp = logits.log_softmax(-1)
    p = logp.exp()
    scale = math.log(logits.shape[1])
    top = logits.argmax(-1)
    vals = [
        float(-logp[torch.arange(len(y)), y].mean()) / scale,
        float((top == y).double().mean()),
        float(-(p * logp).sum(-1).mean()) / scale,
        float(p.max(1).values.mean()),
        float(top.bincount().max()) / len(y),
        float((h > 0).double().mean()),
    ]
    return [round(v, 6) for v in vals]
