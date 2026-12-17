#!/bin/sh
# Необязательная установка локальной модели для Apple Silicon.
set -eu
cd "$(dirname "$0")"
"${PYTHON:-python3}" -m venv .local
.local/bin/python -m pip install -r requirements.txt 'mlx-lm==0.32.2'
mkdir -p .local/qwen
for file in config.json tokenizer_config.json tokenizer.json model.safetensors; do
    dest=".local/qwen/$file"
    if [ ! -s "$dest" ]; then
        curl -fL --retry 2 "https://huggingface.co/mlx-community/Qwen3-1.7B-4bit/resolve/main/$file" -o "$dest.part"
        mv "$dest.part" "$dest"
    fi
done
