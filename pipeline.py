"""The per-layer storage round-trip: rescale -> rotate -> encode -> fault ->
decode -> un-rotate -> un-rescale. Also the weight snapshot/restore used to
reset a model between arms without re-loading it from disk each time.

diagH (the rescale driver) is NOT computed here -- see calib.py for the
calibration pass that builds it from real activations."""
import gc

import torch

from hadamard import get_rot, rotate2
from quantizers import QUANT


def get_target_modules(model, scope):
    """The set of (name, module) pairs every arm operates on. scope="blocks"
    matches QuIP's find_layers-on-decoder-layers convention: every nn.Linear
    inside the transformer blocks, excluding embeddings and the output head.
    Tied weights (e.g. tied embeddings) are de-duplicated so a shared tensor
    is never processed twice."""
    assert scope in ("blocks", "all"), scope
    head = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    seen_params, targets, kept_fp16 = set(), [], []
    for name, mod in model.named_modules():
        if not isinstance(mod, (torch.nn.Linear, torch.nn.Embedding)):
            continue
        if scope == "blocks" and (isinstance(mod, torch.nn.Embedding) or mod is head):
            kept_fp16.append(name or "(root)")
            continue
        if id(mod.weight) in seen_params:
            continue
        seen_params.add(id(mod.weight))
        targets.append((name, mod))
    return targets, kept_fp16


@torch.no_grad()
def compute_scaleWH(W32, diagH):
    """QuIP method.py's preproc_rescale, reproduced exactly from the diagonal:
    H /= H.abs().max() (for a PSD Gram matrix this equals diagH /= diagH.max()),
    scaleWH = (diag(H) / diag(W^T W)) ** (1/4), clamped at 1e-8 as in QuIP."""
    d = diagH.to(W32.device).float()
    d = d / d.max().clamp(min=1e-30)
    diagW2 = W32.square().sum(dim=0)
    d = d.clamp(min=1e-8)
    diagW2 = diagW2.clamp(min=1e-8)
    return (d / diagW2).sqrt().sqrt().clamp(min=1e-8)


@torch.no_grad()
def snapshot_weights(model, scope):
    """CPU-side copy of every in-scope weight, so an arm's mutation can be
    undone without reloading the model from disk."""
    targets, _ = get_target_modules(model, scope)
    return {name: mod.weight.data.detach().clone().cpu() for name, mod in targets}


@torch.no_grad()
def restore_weights(model, snapshot, scope):
    targets, _ = get_target_modules(model, scope)
    for name, mod in targets:
        mod.weight.data.copy_(snapshot[name].to(mod.weight.device))


@torch.no_grad()
def storage_roundtrip(model, rotate, quant, channel=None, scope="blocks", diagH=None):
    """Per in-scope Linear, in exactly this order:

       [rescale] -> [U W V^T] -> encode -> corrupt codes -> decode -> [U^T (.) V] -> [un-rescale]
        clean          rot        quant       FAULT           dequant     unrot          clean

    diagH: None -> no rescale, or a dict {module_name: diag(H)} collected ONCE
    on the clean fp16 model by calib.collect_diag_H -- fault-free by
    construction, since faults only ever strike the stored codes between
    encode and decode."""
    kind = {False: None, None: None}.get(rotate, rotate)
    assert kind in (None, "had"), rotate
    encode, decode = QUANT[quant]
    targets, kept_fp16 = get_target_modules(model, scope)

    for name, mod in targets:
        W = mod.weight.data.float()

        s_wh = None
        if diagH is not None:
            assert name in diagH, f"no calibration diag(H) for {name}"
            s_wh = compute_scaleWH(W, diagH[name])
            W = W * s_wh[None, :]

        rL = get_rot(W.shape[0], W.device, kind)
        rR = get_rot(W.shape[1], W.device, kind)
        W = rotate2(W, rL, rR)

        q, scale = encode(W)
        if channel is not None:
            channel.corrupt_(q)
        W = decode(q, scale)

        W = rotate2(W, rL, rR, back=True)
        if s_wh is not None:
            W = W / s_wh[None, :]

        mod.weight.data = W.half()
        del q, W

    if kept_fp16:
        print(f"  [scope={scope}] fp16, untouched: {', '.join(kept_fp16)}")
    for d in range(torch.cuda.device_count()):
        torch.cuda.synchronize(d)
    gc.collect()
    torch.cuda.empty_cache()
