"""Hardware fault model: a banked local memory with persistent per-bank XOR
fault masks (permanent bit errors) plus per-visit soft-error 'flicker'
(transient bit errors). Tiles wrap around banks as codes stream through.

`bits` is the number of *meaningful* low bits per stored code (8 for today's
int8/gauss-uint8 arms). Storage is still one torch element (int8/uint8) per
code -- no bit-packing -- but only the low `bits` bits are ever flipped, so a
future int4/int2 arm doesn't get corrupted on high bits that don't physically
exist in that quantization's grid.
"""
import math

import torch


class FaultySRAM:

    def __init__(self, ber, flicker_std, n_banks, bank_bytes, bits, seed, device="cpu"):
        self.n_banks, self.bank_bytes, self.bits = n_banks, bank_bytes, bits
        self.flicker_std, self.device = flicker_std, device
        self.tile_counter = 0
        masks = []
        for b in range(n_banks):
            g = torch.Generator(device=device).manual_seed(seed + 1000 * b)
            m = torch.zeros(bank_bytes, dtype=torch.uint8, device=device)
            for bit in range(bits):
                m |= ((torch.rand(bank_bytes, device=device, generator=g) < ber
                       ).to(torch.uint8) << bit)
            masks.append(m)
        self.masks = torch.stack(masks)  # [n_banks, bank_bytes]
        self.flicker_gen = torch.Generator(device=device).manual_seed(seed + 999_999)

    @torch.no_grad()
    def corrupt_(self, codes):
        """XOR-corrupt integer codes in place, streaming them through the banks.
        One tensor element (int8/uint8) = one stored code, regardless of `bits`."""
        flat = codes.reshape(-1).view(torch.uint8)
        n = flat.numel()
        n_tiles = math.ceil(n / self.bank_bytes)
        banks = (self.tile_counter
                 + torch.arange(n_tiles, device=self.device)) % self.n_banks
        full = self.masks[banks].clone()  # [n_tiles, bank_bytes]
        if self.flicker_std > 0:
            p = (torch.randn(n_tiles, generator=self.flicker_gen, device=self.device)
                 * self.flicker_std).clamp(min=0)
            t = torch.zeros_like(full)
            for bit in range(self.bits):
                t |= ((torch.rand(full.shape, device=self.device,
                                  generator=self.flicker_gen)
                       < p[:, None]).to(torch.uint8) << bit)
            full ^= t
        flat ^= full.reshape(-1)[:n].to(flat.device)
        self.tile_counter += n_tiles

    def stats(self):
        bits = sum(int(((self.masks >> b) & 1).sum()) for b in range(self.bits))
        total = self.bits * self.masks.numel()
        return (f"{self.n_banks} banks x {self.bank_bytes}B @ {self.bits}-bit codes, "
                f"static fault density = {bits/total:.4%}")
