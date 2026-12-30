"""Pinned local snapshots only. No text generation, downloads or model-specific code."""

from pathlib import Path

import numpy as np

from ..protocol import load, require, sha

HERE = Path(__file__).resolve().parent
PUBLIC = HERE / "data"
MODELS = load(HERE / "models.json")
MAX_TOKENS = 640
MAX_CALLS = 8
LETTERS = "ABCDEFGH"


def snapshot(model):
    spec = MODELS[model]
    return (
        Path.home()
        / ".cache/huggingface/hub"
        / ("models--" + spec["repository"].replace("/", "--"))
        / "snapshots"
        / spec["revision"]
    )


def load_model(model, folder=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(2)
    root = folder or snapshot(model)
    require(
        all(sha(root / k) == v for k, v in MODELS[model]["files"].items()),
        "Unrecognized model assets",
    )
    opts = {"local_files_only": True, "trust_remote_code": False}
    tokenizer = AutoTokenizer.from_pretrained(root, padding_side="left", **opts)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    ids = [tokenizer.encode(c, add_special_tokens=False) for c in LETTERS]
    require(all(len(x) == 1 for x in ids), "Require single option tokens")
    net = AutoModelForCausalLM.from_pretrained(
        root, **opts, dtype=torch.float32, use_safetensors=True, attn_implementation="sdpa"
    ).eval()

    @torch.inference_mode()
    def score(prompts):
        texts = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": s}], tokenize=False, add_generation_prompt=True
            )
            for s in prompts
        ]
        batch = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False)
        tokens = batch["attention_mask"].sum(dim=1).tolist()
        require(len(tokens) == 2 and max(tokens) <= MAX_TOKENS, "Prompt budget exceeded")
        logits = net(**batch, logits_to_keep=1, use_cache=False).logits[:, -1, [i[0] for i in ids]]
        require(np.isfinite(logits.numpy()).all(), "Nonfinite logits")
        return {"tokens": tokens, "logits": logits.tolist()}

    return score
