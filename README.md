# Fault Robustness of Rotation-Based Quantization

**Question:** once an LLM's quantized weights sit in physical memory, that memory is a
noisy channel — bits flip (retention faults, soft errors). Which weight-storage
transforms protect model quality against this, and by how much?

**Claim tested here:** incoherence processing — the random-Hadamard rotation introduced
by [QuIP](https://arxiv.org/abs/2307.13304) as a *quantization* aid — doubles as a
**zero-redundancy channel code** for weight storage. A bit flip in the rotated domain is
a sparse, large error; the inverse rotation spreads it across all `m·n` weights of the
layer at magnitude `δ/√(m·n)` each. A few catastrophic weight errors become diffuse,
near-Gaussian noise — at zero extra stored bits. We also test whether QuIP's
Hessian-diagonal rescale adds complementary *noise shaping* on top.

We do not reinvent the quantization wheel: the quantizer is deliberately naive 8-bit
(clean 8-bit is ~lossless, so every perplexity point above baseline is attributable to
the fault channel, nothing else). The contribution is the **fault-model hook** and the
controlled comparison built around it.

## Pipeline

```
                     ┌────────────  once per model, fault-free  ────────────┐
                     │ calib.py: 128 × 2048-token windows (wikitext2 train) │
                     │ forward hooks on block Linears  →  diag(Ĥ) = E[x·xᵀ] │
                     └──────────────────────────┬───────────────────────────┘
                                                │ (only arms with rescale)
                                                ▼
 W  (fp16, each block Linear; embeddings/lm_head excluded)
 │
 ├─ 1. rescale      W ← W · diag(s),   s = (diag Ĥ / diag WᵀW)^¼          pipeline.py
 ├─ 2. rotate       W ← U W Vᵀ,        U, V = seeded random-Hadamard      hadamard.py
 ├─ 3. encode       HAD arm: gauss  → uint8, scale = 2.4·RMS(W)           quantizers.py
 │                  RTN arm: absmax → int8,  per-row scale
 │                        │
 │           ┌────────────▼─────────────┐
 │           │ 4. FAULT  (faults.py)    │  ← the object under test
 │           │ stored bytes ⊕ fault mask│
 │           └────────────┬─────────────┘
 │                        │  corrupted codes, clean scale
 ├─ 5. decode       codes → float
 ├─ 6. un-rotate    W ← Uᵀ W V          (exact inverse, same seeded U, V)
 ├─ 7. un-rescale   W ← W / diag(s)
 ▼
 write back fp16  →  perplexity on wikitext2-test and c4-new (data_utils.py)
```

The RTN arm skips step 2/6 (`rotate=None`) and uses the int8 encoder — same rescale
sandwich, same fault channel, same eval. Both encoders store **exactly 1 byte per
weight**, so both branches expose an identical payload to the channel.

## The memory fault model

Models a small banked weight buffer that the whole model streams through — e.g. the
retention faults of an approximate/gain-cell eDRAM at a chosen bit-error rate (BER).

```
 quantized codes of layer ℓ (1 byte per weight, flattened row-major)
 ──────────────────────────────────────────────────────────────────▶  byte stream
        chopped into 6 KB tiles; a GLOBAL counter continues across layers,
        so the entire model streams through the same 48 KB of "physical" memory

  tile t  →  bank (t mod 8)                      8 banks × 6 KB = 48 KB
             ┌────────────────────────────────────────────────────┐
             │ persistent mask M_b   (drawn ONCE per bank:        │
             │   every bit set independently with P = BER)        │
             │        ⊕                                           │
             │ transient mask T      (fresh EVERY visit:          │
             │   p_tile = max(0, N(0, σ_flicker²)),               │
             │   every bit set independently with P = p_tile)     │
             └────────────────────────────────────────────────────┘
  corrupted tile = tile ⊕ M_b ⊕ T          →  decode
```

Per stored byte this realizes `Ŵ = W ⊕ m`, `m = Σ_k b_k·2^k`, `b_k ~ Bernoulli(BER)` —
independent per-bit flips at the target BER, applied to the *stored* representation, so
in a rotated scheme the faults land in the rotated domain and are only spread back
across weight space at un-rotation.

Properties worth knowing:

- **Persistent + transient.** The per-bank masks are fixed defects (same cells corrupt
  the same way forever). Flicker is bursty soft error: half of tile-visits draw zero,
  the rest a half-normal rate (mean added flips ≈ `0.4·σ_flicker` ≈ 8 % of BER here).
- **Spatially correlated, not i.i.d.** The 48 KB defect pattern repeats along the weight
  stream — physical reuse of one buffer — unlike a fully i.i.d. error model. Within one
  bank the bits are i.i.d. Bernoulli(BER). Realized densities: 0.209 % at BER 2e-3,
  1.025 % at BER 1e-2 (sampling noise only).
- **Paired noise.** One seed drives everything, and both branches store the same number
  of bytes in the same order — so the *identical* fault realization hits every scheme.
  Differences between arms are never luck of the draw.
- **Bit-width aware.** Only the low `BITS` bits are ever flipped, so a future 4-bit run
  won't corrupt phantom high bits (8-bit today; change `BITS` + the encoder).

## The experiment (13 arms × 2 eval sets × 4 models)

| arm                        | rotate   | quantizer   | rescale | faults    |
|----------------------------|----------|-------------|---------|-----------|
| `baseline`                 | –        | – (fp16)    | –       | –         |
| `had_clean`                | Hadamard | gauss uint8 | –       | –         |
| `had_rescale_clean`        | Hadamard | gauss uint8 | ✓       | –         |
| `had_faulty@B`             | Hadamard | gauss uint8 | –       | BER = B   |
| `had_rescale_faulty@B`     | Hadamard | gauss uint8 | ✓       | BER = B   |
| `rtn_clean`                | –        | absmax int8 | –       | –         |
| `rtn_rescale_clean`        | –        | absmax int8 | ✓       | –         |
| `rtn_faulty@B`             | –        | absmax int8 | –       | BER = B   |
| `rtn_rescale_faulty@B`     | –        | absmax int8 | ✓       | BER = B   |

with B ∈ {2e-3, 1e-2}. The clean arms are the sanity control (the transform must be
~lossless when the channel is quiet — it is, within ~0.1 PPL of fp16). Models:
Llama-3.2-1B/3B, Llama-2-7B/13B.

## Results

![PPL vs BER](results/plots/ppl_vs_ber_grid.png)

Consistent across all four model sizes and both eval domains:

1. **Rotation is a channel code.** At BER 1e-2 the rotated branch sits 1–4 orders of
   magnitude below raw int8 in perplexity (e.g. Llama-2-7B wikitext2: 100 vs 16 800).
2. **Rescale = noise shaping, but only in the rotated basis.** Inside HAD it recovers
   most of the remaining damage (7B @ 1e-2: 100 → 7.5, vs 5.5 baseline). Inside RTN it
   *hurts* — shaping without flattening backfires. The two mechanisms are complementary,
   not redundant.
3. Larger models are intrinsically more robust; the curves compress with scale.

Raw numbers: `results/results.json`, flat table: `results/table.csv`.

## Running

```bash
python3 -m venv venv && source venv/bin/activate
pip install torch transformers datasets accelerate matplotlib tqdm

# HF token with access to the gated Llama repos (paths configurable in config.py):
echo "hf_..." > /path/to/.hf_token

python run_grid.py --model meta-llama/Llama-3.2-1B   # one model (resumable)
python run_grid.py                                   # the whole grid
python report.py                                     # table + CSV + plot (no GPU)
```

Results are written incrementally and atomically after every arm; a re-run skips arms
already present in `results.json`. `config.py` holds every knob (models, BER conditions,
bank geometry, bit width, calibration/eval protocol) plus a few cluster-specific cache
paths to adjust for your machine.

## Repo map

| file            | role                                                                  |
|-----------------|-----------------------------------------------------------------------|
| `run_grid.py`   | entry point: arms × models loop, snapshot/restore, resume             |
| `pipeline.py`   | the storage round-trip (rescale → rotate → quant → fault → invert)    |
| `faults.py`     | the banked-memory fault channel described above                       |
| `hadamard.py`   | seeded random-Hadamard rotations (butterfly + exact K-blocks), self-tests via `python hadamard.py` |
| `quantizers.py` | gauss (QuIP qfn='b', split into encode/decode) and absmax int8        |
| `calib.py`      | diag(Ĥ) from calibration activations (QuIP's sampling, diagonal only) |
| `data_utils.py` | model loading, GPTQ/QuIP-protocol eval sets, sliding-window PPL       |
| `config.py`     | all knobs                                                             |
| `report.py`     | table, CSV, PPL-vs-BER plot                                           |

## Protocol notes & deviations

- Calibration: 128 × 2048-token windows from wikitext2-**train** (QuIP defaults, QuIP's
  seeded sampling); eval on wikitext2-**test** and c4-new **validation** — the second
  domain guards against calibration-domain bias in the rescale.
- Scope: the seven Linears of each decoder block (QuIP's `find_layers` convention);
  embeddings and `lm_head` stay fp16.
- PPL windowing follows the GPTQ/QuIP protocol (non-overlapping 2048-token windows) with
  two deviations: the trailing partial window is kept (QuIP drops it), and non-finite
  window losses are capped at 20 — needed because heavily faulted arms can genuinely
  produce NaN. Absolute PPLs therefore differ marginally from QuIP's own script;
  comparisons *between arms* are unaffected (identical eval for all).
- The two branches differ in both rotation and quantizer (gauss pairs with rotation
  because rotated weights are near-Gaussian). The clean causal claim is therefore the
  ±rescale comparison *within* each branch and the ±fault comparison *within* each arm;
  HAD-vs-RTN is a scheme-level comparison.

## Built on

- **QuIP** — Chee, Cai, Kuleshov, De Sa, *QuIP: 2-Bit Quantization of Large Language
  Models with Guarantees* (NeurIPS 2023): incoherence processing, the diag(Ĥ) rescale,
  the gaussian quantizer (qfn='b'), calibration protocol.
- **QuIP#** — Tseng et al. (2024): the fast Hadamard construction (butterfly + packed
  exact blocks; block tables originally from N. J. A. Sloane's Hadamard tables, plus the
  Paley construction for prime-adjacent orders).
- **GPTQ** — Frantar et al. (2023): the wikitext2/c4 evaluation protocol.
