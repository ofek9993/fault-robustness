"""Shared results.json read/write: one file, keyed by model_id -> arm -> {dataset: ppl}.
Writes are atomic (write to a temp file, then os.replace) so a crash or a
preempted job never leaves a half-written, corrupt JSON behind."""
import json
import os

from config import RESULTS_JSON


def load_results():
    if os.path.exists(RESULTS_JSON):
        with open(RESULTS_JSON) as f:
            return json.load(f)
    return {}


def save_results(results):
    os.makedirs(os.path.dirname(RESULTS_JSON), exist_ok=True)
    tmp = RESULTS_JSON + ".tmp"
    with open(tmp, "w") as f:
        json.dump(results, f, indent=2, sort_keys=True)
    os.replace(tmp, RESULTS_JSON)


def arm_done(results, model_id, arm, eval_datasets):
    entry = results.get(model_id, {}).get(arm)
    return entry is not None and all(ds in entry for ds in eval_datasets)
