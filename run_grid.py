"""Entry point: run the fault-robustness grid for one model (--model), or every
model in config.MODELS if omitted.

CUDA_LAUNCH_BLOCKING must be set before torch is ever imported (by any module,
transitively) or it has no effect -- hence config is imported first (it does
not import torch) and everything else is imported only after the env var is set.
"""
import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

import config  # noqa: E402  (must precede the env-var sets below)

# /home/<user> isn't writable on the L40 -- redirect $HOME wholesale so every
# library that defaults to ~/.cache/... (triton, hf, etc.) lands somewhere real.
os.environ["HOME"] = config.HOME_SHIM
os.environ["HF_HOME"] = config.HF_CACHE_DIR

if config.DEBUG_CUDA:
    os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

import argparse  # noqa: E402
import gc  # noqa: E402
import time  # noqa: E402

import torch  # noqa: E402

from calib import collect_diag_H  # noqa: E402
from data_utils import eval_ppl, load_model, make_encodings  # noqa: E402
from faults import FaultySRAM  # noqa: E402
from hadamard import preflight_dims  # noqa: E402
from pipeline import restore_weights, snapshot_weights, storage_roundtrip  # noqa: E402
from results_io import arm_done, load_results, save_results  # noqa: E402


def build_arm_specs():
    """Ordered (arm_name, rotate, quant, fault_condition, use_rescale).
    fault_condition is None for the *_clean sanity arms, else (ber, flicker_std)."""
    specs = [("baseline", None, None, None, False)]
    for tag, rotate, quant in [("had", "had", "gauss"), ("rtn", None, "int8")]:
        specs.append((f"{tag}_clean", rotate, quant, None, False))
        specs.append((f"{tag}_rescale_clean", rotate, quant, None, True))
        for lbl, ber, flicker in config.CONDITIONS:
            specs.append((f"{tag}_faulty@{lbl}", rotate, quant, (ber, flicker), False))
            specs.append((f"{tag}_rescale_faulty@{lbl}", rotate, quant, (ber, flicker), True))
    return specs


def run_model(model_id):
    print(f"\n{'=' * 70}\n{model_id}\n{'=' * 70}")
    model, tokenizer = load_model(model_id)
    preflight_dims(model, scope=config.QUANT_SCOPE)

    pristine = snapshot_weights(model, config.QUANT_SCOPE)
    encodings = make_encodings(tokenizer, config.EVAL_DATASETS)

    print(f"Calibrating diag(H) from {config.CALIB_DATASET} "
          f"({config.CALIB_NSAMPLES} samples x {config.CALIB_SEQLEN} tokens)...")
    diagH = collect_diag_H(model, model_id, config.CALIB_DATASET, config.CALIB_NSAMPLES,
                           config.CALIB_SEQLEN, config.CALIB_SEED, config.QUANT_SCOPE,
                           device=model.device)
    restore_weights(model, pristine, config.QUANT_SCOPE)  # calibration is read-only, but be safe

    results = load_results()
    results.setdefault(model_id, {})

    for arm_name, rotate, quant, fault_cond, use_rescale in build_arm_specs():
        if arm_done(results, model_id, arm_name, config.EVAL_DATASETS):
            print(f"[skip] {arm_name} (already in results.json)")
            continue

        restore_weights(model, pristine, config.QUANT_SCOPE)

        if arm_name != "baseline":
            channel = None
            if fault_cond is not None:
                ber, flicker = fault_cond
                channel = FaultySRAM(ber, flicker, config.N_BANKS, config.BANK_BYTES,
                                     config.BITS, config.SEED, device="cpu")
            tick = time.time()
            storage_roundtrip(model, rotate, quant, channel=channel,
                              scope=config.QUANT_SCOPE,
                              diagH=diagH if use_rescale else None)
            print(f"  [{arm_name}] roundtrip: {time.time() - tick:.1f}s")

        row = {}
        for ds in config.EVAL_DATASETS:
            tick = time.time()
            ppl = eval_ppl(model, encodings[ds])
            row[ds] = ppl
            print(f"  [{arm_name}] {ds}: ppl={ppl:.3f}  ({time.time() - tick:.1f}s)")
        results[model_id][arm_name] = row
        save_results(results)

    restore_weights(model, pristine, config.QUANT_SCOPE)
    del model, pristine, diagH
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=None,
                        help="single model id (e.g. meta-llama/Llama-3.2-1B); "
                             "omit to run every model in config.MODELS")
    args = parser.parse_args()

    for model_id in ([args.model] if args.model else config.MODELS):
        run_model(model_id)
