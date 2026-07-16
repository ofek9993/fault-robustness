"""Storage encoders: (a) absmax int8 -- the RTN branch, (b) Gaussian 2.4*rms,
QuIP's qfn='b' -- the HAD branch. Both operate on a float32 weight matrix and
return (integer codes, scale)."""
import torch

from config import BITS


@torch.no_grad()
def int8_encode(w32):
    absmax = w32.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
    scale = absmax / 127.0
    q = torch.clamp(torch.round(w32 / scale), -127, 127).to(torch.int8)
    return q, scale


@torch.no_grad()
def int8_decode(q, scale):
    return q.float() * scale


@torch.no_grad()
def gauss_encode(w32, bits=BITS):
    scale = 2.4 * w32.square().mean().sqrt() + 1e-16
    maxq = 2 ** bits - 1
    q = torch.clamp(torch.round((w32 / scale + 1) / 2 * maxq), 0, maxq).to(torch.uint8)
    return q, scale


@torch.no_grad()
def gauss_decode(q, scale, bits=BITS):
    maxq = 2 ** bits - 1
    return ((q.float() / maxq) * 2 - 1) * scale


QUANT = {"int8": (int8_encode, int8_decode), "gauss": (gauss_encode, gauss_decode)}
