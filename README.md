# Fault Robustness of Rotation-Based Quantization

A fault-injection pipeline for studying how rotation-based post-training quantization
behaves when the quantized weights of an LLM are stored in unreliable memory. A
pre-trained model is quantized with QuIP-style incoherence processing — a
Hessian-diagonal rescale followed by a random Hadamard rotation — after which a memory
fault model injects bit errors into the stored parameters (persistent stuck bits at a
target bit-error rate, plus transient soft errors), and the damaged model is evaluated
by perplexity against its fault-free and unrotated counterparts.

The experiment isolates the storage transform as the only variable. The quantizer is a
plain 8-bit round-to-nearest, lossless in the clean arms, so any perplexity gap between
arms is attributable to how the weights were stored rather than to quantization error.
Both branches store exactly one byte per weight, and a single seed drives the fault
channel, so the identical fault realization strikes every scheme.

The mechanism under study: a bit flip corrupts one stored code — a sparse, large error.
When the weights are stored in a rotated basis, the inverse rotation spreads that error
over all `m·n` weights of the layer at magnitude `δ/√(m·n)` each, turning isolated
catastrophic weight corruption into a low, near-Gaussian noise floor, with no redundant
bits stored:

![single flip: raw vs rotated storage](results/plots/single_flip_spread.png)

The figure shows the measured effect of flipping the MSB of a single stored code in a
256×256 layer: raw int8 storage concentrates the full error on one weight; rotated
storage spreads the same flip flat across all 65,536 weights, reducing the peak
per-weight damage by a factor of √(m·n) = 256. Whether this per-flip picture survives
realistic fault rates on real models, end to end, is what the grid below measures — and
whether QuIP's rescale adds complementary noise shaping on top.
(Reproduce with `python plot_fault_model.py`, CPU-only.)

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
retention faults of an approximate memory at a chosen bit-error rate (BER).

![fault model: mapping, masks, flicker, damage](results/plots/fault_model.png)

Panel (a): the round-robin tile-to-bank mapping — the whole model streams through the
same 48 KB, so the defect pattern repeats every 8 tiles. Panel (b): the persistent
defect masks, drawn once per bank and fixed forever — the same cells corrupt the same
way on every pass. Panel (c): the transient component — each bar is one 6 KB chunk
passing through the memory, with a soft-error rate drawn fresh per visit: about half
the visits draw zero (the gaps), the rest a small burst (a bar at p = 0.002 flips
≈ 100 of that chunk's 49,152 bits, that one time only); these come and go, while the
fixed defects (dashed line) always strike. Panel (d): the resulting damage on one
stored 512×512 matrix — the cyan lines mark the 48 KB period at which the same
physical defect pattern recurs along the weight stream.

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
| `had_faulty@B`             | Hadamard | gauss uint8 | –       | BER B + flicker |
| `had_rescale_faulty@B`     | Hadamard | gauss uint8 | ✓       | BER B + flicker |
| `rtn_clean`                | –        | absmax int8 | –       | –         |
| `rtn_rescale_clean`        | –        | absmax int8 | ✓       | –         |
| `rtn_faulty@B`             | –        | absmax int8 | –       | BER B + flicker |
| `rtn_rescale_faulty@B`     | –        | absmax int8 | ✓       | BER B + flicker |

Every faulty arm applies **both** channel components together — the persistent
per-bank masks at the stated BER and the transient flicker at σ = BER/5:

| condition | persistent BER | flicker σ |
|-----------|----------------|-----------|
| `@2e-3`   | 2×10⁻³         | 4×10⁻⁴    |
| `@1e-2`   | 1×10⁻²         | 2×10⁻³    |

The clean arms are the sanity control (the transform must be ~lossless when the channel
is quiet — it is, within ~0.1 PPL of fp16). Models: Llama-3.2-1B/3B, Llama-2-7B/13B.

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
python plot_fault_model.py                           # fault-model figures (no GPU)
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
| `plot_fault_model.py` | CPU-only README figures (fault-model mapping, single-flip spread) |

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
