"""Fixed parameters of the shipped equal-length subagent cache priority matrix."""

SCENARIO = "subagent_cache_priority"
PROFILE = "qwen3-4b-instruct-2507"
ASSET = f"tokenizers/{PROFILE}.json"
TOKENIZERS_VERSION = "0.22.2"
DEFAULT_SEED = 20261222
WAVES = (1, 3)
PARENT_OUTPUTS = (128, 256, 512)
CHILD_OUTPUTS = (16, 32, 64)
SAMPLES = 3
CASE_COUNT = len(WAVES) * len(PARENT_OUTPUTS) * len(CHILD_OUTPUTS) * SAMPLES
PROMPT_BLOCK_TOKENS = 64
KV_BLOCK_TOKENS = 128
KV_BLOCKS = 384
WORDS = (" test", " path", " check", " file", " read", " call", " code", " data")

# Prompt sizes exclude role prefixes and the chat template.
PARENT_CONTEXT = 40 * 1024
CHILD_CONTEXT = 3 * 1024
EARLY_RETURN_CONTEXT = 4 * 1024
CHILD_FOLLOWUP = 512
RESUME_INPUT = {1: 4 * 1024, 3: 1024}
SUMMARY_INPUT = {1: 2 * 1024, 3: 1024}

TRACE_FORMAT = {"prompt_block_tokens": PROMPT_BLOCK_TOKENS, "children_per_wave": 5}


# Exact tokenizer asset shipped with the reference 54-case Qwen3 package.
TOKENIZER_SHA256 = "sha256:aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
