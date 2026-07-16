"""Randomized Hadamard rotation: U = (1/sqrt n) * H_n * diag(s), H_n the order-n
+-1 Hadamard matrix (not a generic random orthogonal draw -- see config/notes).
Ported from the dry-run notebook; self-tests moved behind __main__ instead of
running on every import.
"""
import base64
import math

import torch

from config import ROT_SEED, MAX_HAD_BLOCK

# 4 exact +-1 Hadamard blocks (12, 20, 108, 172 -- exactly the ones our
# grid's models actually need), bit-packed row-major: bit 1 -> +1, bit 0 -> -1.
# --------------------------------------------------------------------------
_PACKED_HAD = {
    12: "gA0d6OtH2j7R9ou0najtx2o7",
    20: "gAANhXnsK8thXpsK/NhX5sK/NhX5sKvNhd5sKvNh15sKvNiV5sivNoV5vCvN4V5rCvM=",
    108: ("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"
         "l75qiX4b"),
    172: ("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"
         "rzE="),
}


def _unpack_had_block(K: int) -> torch.Tensor:
    raw = torch.tensor(list(base64.b64decode(_PACKED_HAD[K])), dtype=torch.int64)
    bits = ((raw.unsqueeze(1) >> torch.arange(7, -1, -1)) & 1).reshape(-1)[:K * K]
    return (bits.float() * 2 - 1).view(K, K)


def _is_prime(q: int) -> bool:
    if q < 2:
        return False
    if q % 2 == 0:
        return q == 2
    f = 3
    while f * f <= q:
        if q % f == 0:
            return False
        f += 2
    return True


def _paley1(K: int) -> torch.Tensor:
    """Paley construction I: KxK Hadamard matrix for K = q+1, q prime, q = 3 (mod 4),
    built from the quadratic-residue (Legendre) character of F_q."""
    q = K - 1
    assert _is_prime(q) and q % 4 == 3, f"Paley I needs K-1 prime, = 3 mod 4 (got K={K})"
    chi = torch.zeros(q)
    chi[[pow(a, 2, q) for a in range(1, q)]] = 1.0
    chi[chi == 0] = -1.0
    chi[0] = 0.0
    i = torch.arange(q)
    Q = chi[(i[:, None] - i[None, :]) % q]
    H = torch.empty(K, K)
    H[0, 0] = 1
    H[0, 1:] = 1
    H[1:, 0] = -1
    H[1:, 1:] = Q + torch.eye(q)
    return H


_had_block_cache = {}


def _get_had_block(K: int) -> torch.Tensor:
    if K not in _had_block_cache:
        H = _unpack_had_block(K) if K in _PACKED_HAD else _paley1(K)
        assert torch.allclose(H @ H.T, K * torch.eye(K)), f"block {K}: H H^T != K*I ?!"
        _had_block_cache[K] = H
    return _had_block_cache[K]


def _resolve_hadK(n: int, max_block=None):
    """Decompose n = K * 2^m, K a constructible Hadamard order (K=1 for pure
    powers of two). Strips the 2s first, then finds the smallest block for the
    odd cofactor: table, else Paley I. Returns (K, source) or None."""
    if max_block is None:
        max_block = MAX_HAD_BLOCK
    if n < 1:
        return None
    r = n
    while r % 2 == 0:
        r //= 2
    if r == 1:
        return (1, "pow2")
    K = 4 * r
    while K <= n:
        if K <= max_block:
            if K in _PACKED_HAD:
                return (K, "table")
            if _is_prime(K - 1):
                return (K, "paley")
        K *= 2
    return None


@torch.no_grad()
def matmul_hadU(X, hadK, K, transpose=False, s_pre=None, s_post=None,
                chunk_budget_bytes=128 << 20):
    """Multiply the last dim of X by the orthonormal H_n / sqrt(n): an in-place
    butterfly (doubling) pass followed by one KxK block matmul. Processed in
    row-chunks to bound scratch memory instead of cloning the whole matrix."""
    n = X.shape[-1]
    Xf = X.contiguous().view(-1, n)
    out = torch.empty_like(Xf)
    rows = max(1, chunk_budget_bytes // max(1, n * Xf.element_size()))
    B = None
    if K > 1:
        B = (hadK.T if transpose else hadK).to(Xf.device, Xf.dtype)
    for i in range(0, Xf.shape[0], rows):
        blk = Xf[i:i + rows]
        if s_pre is not None:
            input = (blk * s_pre.to(blk.dtype)).view(-1, n, 1)
        else:
            input = blk.clone().view(-1, n, 1)
        output = torch.empty_like(input)
        while input.shape[1] > K:
            input = input.view(input.shape[0], input.shape[1] // 2, 2, input.shape[2])
            output = output.view(input.shape)
            output[:, :, 0, :] = input[:, :, 0, :] + input[:, :, 1, :]
            output[:, :, 1, :] = input[:, :, 0, :] - input[:, :, 1, :]
            output = output.view(input.shape[0], input.shape[1], -1)
            (input, output) = (output, input)
        del output
        if K > 1:
            input = B.unsqueeze(0) @ input
        out[i:i + rows] = input.view(blk.shape)
        del input
    out /= math.sqrt(n)
    if s_post is not None:
        out *= s_post.to(out.dtype)
    return out.view(X.shape)


class HadRot:
    """Randomized orthonormal Hadamard rotation on the last dim:
    U = (1/sqrt n) * H_n * diag(s), with seeded random signs s.
    apply(X) = X @ U^T (rotate); applyT(X) = X @ U (un-rotate)."""
    kind = "had"

    def __init__(self, n, device):
        K, src = _resolve_hadK(n)
        self.n, self.K, self.src = n, K, src
        self.hadK = None if K == 1 else _get_had_block(K).to(device)
        g = torch.Generator(device="cpu").manual_seed(ROT_SEED + n)
        self.s = (torch.randint(0, 2, (n,), generator=g).float() * 2 - 1).to(device)

    @torch.no_grad()
    def apply(self, X):
        return matmul_hadU(X, self.hadK, self.K, s_pre=self.s)

    @torch.no_grad()
    def applyT(self, X):
        return matmul_hadU(X, self.hadK, self.K, transpose=True, s_post=self.s)


_had_cache = {}


def had_rot(n, device):
    key = (n, str(device))
    if key not in _had_cache:
        if _resolve_hadK(n) is None:
            r = n
            while r % 2 == 0:
                r //= 2
            raise ValueError(f"dim {n}: no K*2^m Hadamard decomposition "
                             f"(odd part {r}, no block <= {MAX_HAD_BLOCK})")
        _had_cache[key] = HadRot(n, device)
    return _had_cache[key]


def get_rot(n, device, kind):
    """kind in {None, "had"}. None -> that axis is left unrotated."""
    if kind is None:
        return None
    assert kind == "had", f"only 'had' supported, got {kind!r}"
    return had_rot(n, device)


@torch.no_grad()
def rotate2(W, rL, rR, back=False):
    """W -> U W V^T (forward) or U^T W V (back); rL acts on dim 0, rR on dim 1.
    Either may be None (that axis unrotated)."""
    if rR is not None:
        W = rR.applyT(W) if back else rR.apply(W)
    if rL is not None:
        W = W.transpose(0, 1).contiguous()
        W = rL.applyT(W) if back else rL.apply(W)
        W = W.transpose(0, 1).contiguous()
    return W


def preflight_dims(model, scope="blocks"):
    """Every dim that will actually be rotated must decompose as K*2^m. Under
    scope="blocks" embeddings/lm_head are out of scope and only reported."""
    head = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    from collections import defaultdict
    dims, out_of_scope = defaultdict(set), []
    for name, mod in model.named_modules():
        if not isinstance(mod, (torch.nn.Linear, torch.nn.Embedding)):
            continue
        if scope == "blocks" and (isinstance(mod, torch.nn.Embedding) or mod is head):
            out_of_scope.append(name or "(root)")
            continue
        for d in mod.weight.shape:
            dims[d].add(name.split(".")[-1] if name else name)
    bad = []
    print(f"{'dim':>8}  {'decomposition':<16}{'source':<8}example layers  [scope={scope}]")
    print("-" * 70)
    for d in sorted(dims):
        res = _resolve_hadK(d)
        ex = ", ".join(sorted(dims[d])[:4])
        if res is None:
            bad.append(d)
            print(f"{d:>8}  {'NO DECOMPOSITION':<16}{'--':<8}{ex}")
        else:
            K, src = res
            dec = "2^%d" % int(math.log2(d)) if K == 1 else "%d * 2^%d" % (K, int(math.log2(d // K)))
            print(f"{d:>8}  {dec:<16}{src:<8}{ex}")
    if out_of_scope:
        print(f"  fp16, untouched (out of scope): {', '.join(out_of_scope)}")
    if bad:
        raise ValueError(f"in-scope dims {bad} have no K*2^m Hadamard decomposition")


if __name__ == "__main__":
    for _K in sorted(_PACKED_HAD):
        _get_had_block(_K)
    print(f"[had] {len(_PACKED_HAD)} packed table blocks verified: {sorted(_PACKED_HAD)}")

    _n = 88
    _U = HadRot(_n, "cpu").apply(torch.eye(_n, dtype=torch.float64))
    assert torch.allclose(_U @ _U.T, torch.eye(_n, dtype=torch.float64), atol=1e-10)
    assert ((_U.abs() * math.sqrt(_n)) - 1).abs().max() < 1e-9
    print(f"[had] dense cross-check n={_n}: U orthonormal, every |U_ij| = 1/sqrt(n) -> mu = 1.0 exact")

    # hidden_size / intermediate_size actually in play across the grid models:
    # Llama-3.2-1B: 2048/8192, Llama-3.2-3B: 3072/8192,
    # Llama-2-7b-hf: 4096/11008, Llama-2-13b-hf: 5120/13824
    for _n in [2048, 3072, 4096, 5120, 8192, 11008, 13824]:
        _r = HadRot(_n, "cpu")
        _x = torch.randn(4, _n, dtype=torch.float64)
        _err = (_r.applyT(_r.apply(_x)) - _x).abs().max().item()
        _e = torch.zeros(_n, dtype=torch.float64)
        _e[_n // 3] = 1.0
        _flat = (_r.apply(_e).abs() * math.sqrt(_n) - 1).abs().max().item()
        print(f"[had] n={_n:6d} = {_r.K:4d}*2^{int(math.log2(_n // _r.K))} ({_r.src:5s})   "
              f"roundtrip err = {_err:.1e}   flatness dev = {_flat:.1e}")
