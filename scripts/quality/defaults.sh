# defaults.sh -- what the quality comparison measures (sourced by run.sh on
# the machine that measures and by config.sh on the workstation). Override
# any of these in the environment. No account settings here.

# model files, by the names of the stock Unsloth GGUF files
: "${MODELS:=Qwen3-0.6B-Q8_0.gguf Qwen3-0.6B-Q4_K_M.gguf Qwen3-0.6B-Q4_K_S.gguf Qwen3-0.6B-Q5_K_M.gguf Qwen3-0.6B-Q6_K.gguf Qwen3-0.6B-BF16.gguf Qwen3-1.7B-Q4_K_M.gguf Qwen3.5-2B-Q8_0.gguf Qwen3.5-2B-Q4_K_M.gguf}"

# llama.cpp: a release tag and the commit it must be (the one of docs/BENCHMARKS.md)
: "${LLAMA_REPO:=https://github.com/ggml-org/llama.cpp}"
: "${LLAMA_TAG:=b12855}"
: "${LLAMA_COMMIT:=9a278b02b83d476d7c9758c8c91e32392f896e66}"

# the text: wikitext-2 raw, test split (the file llama.cpp's scripts/get-wikitext-2.sh fetches)
: "${WIKI_URL:=https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip}"
: "${WIKI_SHA256:=173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08}"   # of wikitext-2-raw/wiki.test.raw, 1290590 bytes

: "${N_TOKENS:=20480}"          # first N tokens of the text: N / CTX chunks
: "${CTX:=512}"                 # llama-perplexity's default; the second half of every chunk is scored
: "${EXACT_CHUNKS:=8}"          # chunks the exact build runs too
: "${CROSS_CHUNKS:=8}"          # chunks of llama.cpp's own comparison (llama-perplexity --kl-divergence)
: "${BUDGET_S:=1500}"           # wall-clock seconds per model file
: "${THREADS:=0}"               # -t of both programs; 0: each one's default
