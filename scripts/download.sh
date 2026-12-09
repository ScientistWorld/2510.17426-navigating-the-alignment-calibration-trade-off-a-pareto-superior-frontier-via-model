#!/bin/bash
# Download every external artifact this environment needs into data/downloads/.
#
#   Qwen/Qwen2.5-7B            (pre-trained parent, PT)        ~15 GB
#   Qwen/Qwen2.5-7B-Instruct   (instruction-tuned parent, IT)  ~15 GB
#
# Both are pinned to the Hugging Face revisions used to build the gym. The
# MMLU-Pro questions are agent-authored derived files committed to git:
#   data/mmlu_pro_train.jsonl       visible half of the MMLU-Pro test split (with answers)
#   data/mmlu_pro_validation.jsonl  the 70-question MMLU-Pro validation split (few-shot pool)
# (built from TIGER-Lab/MMLU-Pro; see data/README.md).
#
# Idempotent: files that already exist are skipped.

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

download_file() {
  local url="$1" out="$2"
  if [ ! -s "$out" ]; then
    mkdir -p "$(dirname "$out")"
    curl -L --fail --retry 5 --retry-delay 5 "$url" -o "$out.part"
    mv "$out.part" "$out"
  fi
}

download_model() {
  local repo="$1" revision="$2" out_dir="$3"
  for file in config.json generation_config.json tokenizer_config.json tokenizer.json vocab.json \
              merges.txt LICENSE model.safetensors.index.json \
              model-00001-of-00004.safetensors model-00002-of-00004.safetensors \
              model-00003-of-00004.safetensors model-00004-of-00004.safetensors; do
    download_file "https://huggingface.co/${repo}/resolve/${revision}/${file}" "${out_dir}/${file}"
  done
}

download_model "Qwen/Qwen2.5-7B" "d149729398750b98c0af14eb82c78cfe92750796" \
  "data/downloads/models/Qwen2.5-7B"
download_model "Qwen/Qwen2.5-7B-Instruct" "a09a35458c702b33eeacc393d103063234e8bc28" \
  "data/downloads/models/Qwen2.5-7B-Instruct"

echo "Downloads complete."
