"""Model loading, held-out eval-set tokenization, and sliding-window PPL eval."""
import math

import torch
from tqdm import tqdm

from config import (ATTN_IMPL, EVAL_STRIDE, EVAL_WINDOW, FORCE_SINGLE_GPU,
                     MAX_EVAL_TOKENS, read_hf_token)


def gpu_mem_report(tag=""):
    for d in range(torch.cuda.device_count()):
        a = torch.cuda.memory_allocated(d) / 2 ** 30
        t = torch.cuda.get_device_properties(d).total_memory / 2 ** 30
        print(f"  [mem{(' ' + tag) if tag else ''}] cuda:{d}  {a:5.2f} / {t:.1f} GiB allocated")


def make_encodings(tokenizer, eval_datasets):
    """One tokenized eval stream per dataset, held-out splits only:
    wikitext2 -> TEST split, docs joined by \\n\\n (QuIP/GPTQ protocol);
    c4-new    -> first 1100 docs of a c4 VALIDATION shard joined by spaces,
                 truncated to 256*seqlen tokens (QuIP's get_c4_new protocol)."""
    encs = {}
    for ds in eval_datasets:
        if ds == "wikitext2":
            from datasets import load_dataset
            t = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
            e = tokenizer("\n\n".join(t["text"]), return_tensors="pt")
        elif ds == "c4-new":
            from datasets import load_dataset
            v = load_dataset("allenai/c4",
                             data_files={"validation": "en/c4-validation.00000-of-00008.json.gz"},
                             split="validation")
            e = tokenizer(" ".join(v[:1100]["text"]), return_tensors="pt")
            e.input_ids = e.input_ids[:, :256 * EVAL_WINDOW]
        else:
            raise ValueError(ds)
        if MAX_EVAL_TOKENS:
            e.input_ids = e.input_ids[:, :MAX_EVAL_TOKENS]
        encs[ds] = e
        print(f"eval[{ds}]: {e.input_ids.shape[1]:,} tokens")
    return encs


def load_model(model_id):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    token = read_hf_token()
    tokenizer = AutoTokenizer.from_pretrained(model_id, token=token, use_fast=False)
    device_map = ({"": 0} if FORCE_SINGLE_GPU else "balanced") if torch.cuda.is_available() else None
    load_kwargs = dict(token=token, device_map=device_map, attn_implementation=ATTN_IMPL)
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float16, **load_kwargs)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16, **load_kwargs)
    if next(model.parameters()).dtype != torch.float16:
        model = model.half()
    model.eval()
    gpu_mem_report("after load")
    return model, tokenizer


@torch.no_grad()
def eval_ppl(model, encodings, stride=None, window=None):
    stride = EVAL_STRIDE if stride is None else stride
    window = EVAL_WINDOW if window is None else window
    max_length = min(getattr(model.config, "max_position_embeddings", window), window)
    seq_len = encodings.input_ids.size(1)
    nlls, prev_end_loc, n_bad = [], 0, 0
    for begin_loc in tqdm(range(0, seq_len, stride), leave=False):
        end_loc = min(begin_loc + max_length, seq_len)
        trg_len = end_loc - prev_end_loc
        input_ids = encodings.input_ids[:, begin_loc:end_loc].to(model.device)
        target_ids = input_ids.clone()
        target_ids[:, :-trg_len] = -100
        loss = model(input_ids, labels=target_ids, use_cache=False).loss
        if not torch.isfinite(loss):
            n_bad += 1
            loss = torch.tensor(20.0, device=loss.device)
        nlls.append(loss * trg_len)
        prev_end_loc = end_loc
        if end_loc == seq_len:
            break
    if n_bad:
        print(f"  (capped {n_bad}/{len(nlls)} non-finite windows -> weights badly damaged)")
    return torch.exp(torch.stack(nlls).sum() / end_loc).item()
