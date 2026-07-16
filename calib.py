"""Calibration: collects diag(H) per in-scope Linear layer, fault-free, from
real activations -- this is what feeds compute_scaleWH's rescale factor.

Sampling procedure mirrors QuIP's datautils.get_wikitext2/get_c4 exactly
(same seeded random nsamples of seqlen-length windows from the tokenized
train split), but only the diagonal of X^T X is accumulated, not the full
H matrix -- QuIP needs full H for GPTQ-style column updates, we only ever
need diag(H) for the rescale, so this is a much cheaper hook.
"""
import random

import torch

from pipeline import get_target_modules


def _load_calib_text(dataset, model_id, seqlen, nsamples, seed):
    from datasets import load_dataset
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=False)

    if dataset == "wikitext2":
        train = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
        enc = tokenizer("\n\n".join(train["text"]), return_tensors="pt")
    elif dataset == "c4":
        train = load_dataset("allenai/c4", data_files={
            "train": "en/c4-train.00000-of-01024.json.gz"}, split="train")
        rng = random.Random(seed)
        enc = None
        while enc is None:
            i = rng.randint(0, len(train) - 1)
            cand = tokenizer(train[i]["text"], return_tensors="pt")
            if cand.input_ids.shape[1] > seqlen * nsamples:
                enc = cand
    else:
        raise ValueError(f"unsupported calibration dataset: {dataset!r}")

    rng = random.Random(seed)
    samples = []
    for _ in range(nsamples):
        i = rng.randint(0, enc.input_ids.shape[1] - seqlen - 1)
        samples.append(enc.input_ids[:, i:i + seqlen])
    return samples


@torch.no_grad()
def collect_diag_H(model, model_id, dataset, nsamples, seqlen, seed, scope, device):
    """Returns {module_name: diag(H) [in_features]}, fault-free, from real
    calibration activations -- exactly what compute_scaleWH consumes."""
    targets, _ = get_target_modules(model, scope)
    diag_acc = {name: torch.zeros(mod.weight.shape[1], dtype=torch.float64, device=device)
                for name, mod in targets}
    nsamples_seen = {name: 0 for name, _ in targets}

    def make_hook(name):
        def hook(_module, inp, _out):
            x = inp[0]
            if x.dim() == 3:
                x = x.reshape(-1, x.shape[-1])
            diag_acc[name] += x.to(torch.float64).square().sum(dim=0)
            nsamples_seen[name] += x.shape[0]
        return hook

    handles = [mod.register_forward_hook(make_hook(name)) for name, mod in targets]

    samples = _load_calib_text(dataset, model_id, seqlen, nsamples, seed)
    was_training = model.training
    model.eval()
    use_cache = model.config.use_cache
    model.config.use_cache = False
    for inp in samples:
        model(inp.to(device))
    model.config.use_cache = use_cache
    model.train(was_training)

    for h in handles:
        h.remove()

    return {name: (diag_acc[name] / max(1, nsamples_seen[name])).float().cpu()
            for name in diag_acc}
