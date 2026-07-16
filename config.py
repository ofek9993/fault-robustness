"""Grid configuration: models, fault conditions, quant/rotation/eval params."""
import os

MODELS = [
    "meta-llama/Llama-3.2-1B",
    "meta-llama/Llama-3.2-3B",
    "meta-llama/Llama-2-7b-hf",
    "meta-llama/Llama-2-13b-hf",
]

# (label, BER, FLICKER_STD) -- same channel definition across all models
CONDITIONS = [
    ("2e-3", 2e-3, 4e-4),
    ("1e-2", 1e-2, 2e-3),
]

SEED = 0
N_BANKS, BANK_BYTES = 8, 6 * 1024
BITS, ROT_SEED, MAX_HAD_BLOCK = 8, 1234, 4096
QUANT_SCOPE = "blocks"  # QuIP scope: block Linears only, no embed/lm_head

# calibration (drives ONLY the rescale; collected fault-free, once per model)
CALIB_DATASET = "wikitext2"
CALIB_NSAMPLES = 128
CALIB_SEQLEN = 2048
CALIB_SEED = 0

# PPL eval on several datasets -- anti-bias check
EVAL_DATASETS = ["wikitext2", "c4-new"]
EVAL_WINDOW = 2048
EVAL_STRIDE = 2048
MAX_EVAL_TOKENS = None  # set an int for a quick dry run, None for full eval sets

ATTN_IMPL = "sdpa"  # PyTorch fused attention; transformers' modern default
FORCE_SINGLE_GPU = True
DEBUG_CUDA = True  # forces sync CUDA execution; turn off once a clean run is confirmed

RESULTS_JSON = os.path.join(os.path.dirname(__file__), "results", "results.json")
PLOTS_DIR = os.path.join(os.path.dirname(__file__), "results", "plots")
HF_TOKEN_FILE = "/data/ofek0803/.hf_token"
HF_CACHE_DIR = "/data/ofek0803/hf_cache"  # NOT /home -- unwritable/absent on the L40 node
HOME_SHIM = "/data/ofek0803/home_shim"  # redirects any lib defaulting to $HOME/.cache/... (triton, etc.)


def read_hf_token() -> str:
    with open(HF_TOKEN_FILE) as f:
        return f.read().strip()
