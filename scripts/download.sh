#!/bin/bash
# Download all data and models needed for this environment.
#
# Estimated total download size: ~6 GB
# Estimated disk usage after extraction: ~6 GB

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

mkdir -p data/downloads/models/Qwen2.5-1.5B
mkdir -p data/downloads/models/Qwen2.5-1.5B-Instruct
mkdir -p data/downloads/mmlu_pro

download_file() {
  local url="$1"
  local out="$2"
  if [ ! -s "$out" ]; then
    mkdir -p "$(dirname "$out")"
    curl -L --fail --retry 5 --retry-delay 5 "$url" -o "$out"
  fi
}

download_qwen_model() {
  local repo="$1"
  local out_dir="$2"
  for file in config.json generation_config.json tokenizer_config.json tokenizer.json vocab.json merges.txt LICENSE README.md .gitattributes model.safetensors; do
    download_file "https://huggingface.co/${repo}/resolve/main/${file}" "${out_dir}/${file}"
  done
}

download_qwen_model "Qwen/Qwen2.5-1.5B" "data/downloads/models/Qwen2.5-1.5B"
download_qwen_model "Qwen/Qwen2.5-1.5B-Instruct" "data/downloads/models/Qwen2.5-1.5B-Instruct"

download_file \
  "https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro/resolve/main/data/test-00000-of-00001.parquet" \
  "data/downloads/mmlu_pro/test.parquet"

download_file \
  "https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro/resolve/main/data/validation-00000-of-00001.parquet" \
  "data/downloads/mmlu_pro/validation.parquet"

if python -c "import datasets" >/dev/null 2>&1; then
  python data/mmlu_pro_subset.py \
    --input data/downloads/mmlu_pro/test.parquet \
    --output data/mmlu_pro_eval.jsonl \
    --limit "${MMLU_PRO_LIMIT:-120}" \
    --seed 2026

  python data/mmlu_pro_subset.py \
    --input data/downloads/mmlu_pro/validation.parquet \
    --output data/mmlu_pro_fewshot.jsonl \
    --limit 70 \
    --seed 2026
else
  echo "Python package 'datasets' is not installed; leaving tracked eval JSONL files unchanged."
  python data/mmlu_pro_rows_api.py \
    --split validation \
    --output data/mmlu_pro_fewshot.jsonl \
    --length 70
fi
