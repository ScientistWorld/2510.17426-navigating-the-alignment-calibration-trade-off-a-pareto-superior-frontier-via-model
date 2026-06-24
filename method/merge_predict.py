#!/usr/bin/env python3
"""Run PT/IT model interpolation and multiple-choice prediction."""

from __future__ import annotations

import argparse
import gc
import json
import math
import shutil
from pathlib import Path

import torch
from safetensors.torch import safe_open
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


CHOICE_PREFIXES = [chr(ord("A") + i) for i in range(26)]


def load_examples(path: Path, limit: int | None) -> list[dict]:
    examples = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                examples.append(json.loads(line))
            if limit and len(examples) >= limit:
                break
    return examples


def format_question(example: dict, include_answer: bool) -> str:
    options = "\n".join(
        f"{CHOICE_PREFIXES[i]}. {option}" for i, option in enumerate(example["options"])
    )
    prompt = (
        "Answer the following multiple-choice question. "
        "Choose the single best option and reply with only the letter.\n\n"
        f"Question: {example['question']}\n{options}\nAnswer:"
    )
    if include_answer:
        prompt += f" {CHOICE_PREFIXES[int(example['answer_index'])]}"
    return prompt


def load_fewshot_by_category(path: Path | None, n_shots: int) -> dict[str, list[dict]]:
    if path is None or n_shots <= 0:
        return {}
    examples = load_examples(path, None)
    grouped: dict[str, list[dict]] = {}
    for example in examples:
        grouped.setdefault(str(example.get("category") or "unknown"), []).append(example)
    return grouped


def format_prompt(example: dict, fewshot_by_category: dict[str, list[dict]], n_shots: int) -> str:
    category = str(example.get("category") or "unknown")
    shots = fewshot_by_category.get(category, [])[:n_shots]
    if not shots:
        return format_question(example, include_answer=False)
    shot_text = "\n\n".join(format_question(shot, include_answer=True) for shot in shots)
    return f"{shot_text}\n\n{format_question(example, include_answer=False)}"


def option_logprobs(model, tokenizer, prompt: str, n_options: int, device: torch.device) -> list[float]:
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
    with torch.inference_mode():
        logits = model(input_ids).logits[0, -1].float()
        log_probs = torch.log_softmax(logits, dim=-1)

    scores = []
    for label in CHOICE_PREFIXES[:n_options]:
        variants = [label, f" {label}"]
        variant_scores = []
        for variant in variants:
            ids = tokenizer.encode(variant, add_special_tokens=False)
            if ids:
                variant_scores.append(float(log_probs[ids[-1]].detach().cpu()))
        scores.append(max(variant_scores))
    return scores


def probabilities_from_logprobs(logprobs: list[float]) -> list[float]:
    max_logprob = max(logprobs)
    exp_values = [math.exp(v - max_logprob) for v in logprobs]
    total = sum(exp_values)
    return [v / total for v in exp_values]


def method_name_for_lambda(merge_method: str, lam: float) -> str:
    if lam == 0.0:
        return "qwen25_15b_pt"
    if lam == 1.0:
        return "qwen25_15b_it"
    return f"qwen25_15b_{merge_method}_lambda_{lam:.1f}".replace(".", "p")


def tensor_slerp(a: torch.Tensor, b: torch.Tensor, lam: float) -> torch.Tensor:
    if not torch.is_floating_point(a):
        return b.clone() if lam >= 0.5 else a.clone()
    a32 = a.float()
    b32 = b.float()
    a_norm = torch.linalg.vector_norm(a32)
    b_norm = torch.linalg.vector_norm(b32)
    if a_norm == 0 or b_norm == 0:
        return ((1.0 - lam) * a32 + lam * b32).to(dtype=a.dtype)
    dot = torch.clamp(torch.sum(a32 * b32) / (a_norm * b_norm), -1.0, 1.0)
    omega = torch.acos(dot)
    if torch.abs(omega) < 1e-6:
        return ((1.0 - lam) * a32 + lam * b32).to(dtype=a.dtype)
    merged = (
        torch.sin((1.0 - lam) * omega) / torch.sin(omega) * a32
        + torch.sin(lam * omega) / torch.sin(omega) * b32
    )
    return merged.to(dtype=a.dtype)


def find_safetensors(model_dir: Path) -> list[Path]:
    files = sorted(model_dir.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"No safetensors files found in {model_dir}")
    return files


def load_tensor_map(model_dir: Path) -> dict[str, Path]:
    mapping: dict[str, Path] = {}
    for file_path in find_safetensors(model_dir):
        with safe_open(file_path, framework="pt", device="cpu") as handle:
            for key in handle.keys():
                mapping[key] = file_path
    return mapping


def read_tensor(file_path: Path, key: str) -> torch.Tensor:
    with safe_open(file_path, framework="pt", device="cpu") as handle:
        return handle.get_tensor(key)


def resolve_tensor_key(key: str, tensor_map: dict[str, Path], config) -> str | None:
    """Map model state keys to checkpoint tensor keys for tied-weight checkpoints."""
    if key in tensor_map:
        return key
    if (
        key == "lm_head.weight"
        and getattr(config, "tie_word_embeddings", False)
        and "model.embed_tokens.weight" in tensor_map
    ):
        return "model.embed_tokens.weight"
    return None


def copy_tokenizer_files(source: Path, target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    for name in [
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
        "merges.txt",
        "special_tokens_map.json",
    ]:
        src = source / name
        if src.exists():
            shutil.copy2(src, target / name)


def build_model(base_dir: Path, instruct_dir: Path, lam: float, method: str, device: torch.device):
    if lam == 0.0:
        return AutoModelForCausalLM.from_pretrained(
            base_dir, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True
        ).to(device).eval()
    if lam == 1.0:
        return AutoModelForCausalLM.from_pretrained(
            instruct_dir, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True
        ).to(device).eval()

    config = AutoConfig.from_pretrained(base_dir)
    config.torch_dtype = torch.bfloat16
    model = AutoModelForCausalLM.from_config(config).to(dtype=torch.bfloat16)
    base_map = load_tensor_map(base_dir)
    instruct_map = load_tensor_map(instruct_dir)
    state = model.state_dict()

    missing = [
        key
        for key in state
        if resolve_tensor_key(key, base_map, config) is None
        or resolve_tensor_key(key, instruct_map, config) is None
    ]
    if missing:
        raise KeyError(f"Missing tensors for merge: {missing[:5]}")

    with torch.no_grad():
        for key, param in state.items():
            base_key = resolve_tensor_key(key, base_map, config)
            instruct_key = resolve_tensor_key(key, instruct_map, config)
            assert base_key is not None and instruct_key is not None
            base_tensor = read_tensor(base_map[base_key], base_key)
            instruct_tensor = read_tensor(instruct_map[instruct_key], instruct_key)
            if method == "linear":
                merged = ((1.0 - lam) * base_tensor.float() + lam * instruct_tensor.float()).to(param.dtype)
            elif method == "slerp":
                merged = tensor_slerp(base_tensor, instruct_tensor, lam).to(param.dtype)
            else:
                raise ValueError(f"Unsupported merge method: {method}")
            param.copy_(merged)

    return model.to(device).eval()


def run_for_lambda(
    args,
    tokenizer,
    examples: list[dict],
    fewshot_by_category: dict[str, list[dict]],
    lam: float,
    device: torch.device,
) -> Path:
    model = build_model(Path(args.base_model), Path(args.instruct_model), lam, args.merge_method, device)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"{args.merge_method}_lambda_{lam:.2f}".replace(".", "p")
    pred_path = output_dir / f"{suffix}.jsonl"

    with pred_path.open("w", encoding="utf-8") as handle:
        for idx, example in enumerate(examples):
            prompt = format_prompt(example, fewshot_by_category, args.n_shots)
            logprobs = option_logprobs(model, tokenizer, prompt, len(example["options"]), device)
            probs = probabilities_from_logprobs(logprobs)
            pred = int(max(range(len(probs)), key=lambda i: probs[i]))
            handle.write(
                json.dumps(
                    {
                        "example_index": idx,
                        "question_id": example.get("question_id", ""),
                        "category": example.get("category", ""),
                        "lambda": lam,
                        "merge_method": args.merge_method,
                        "pred_index": pred,
                        "label_index": int(example["answer_index"]),
                        "confidence": float(probs[pred]),
                        "option_probs": probs,
                    },
                    ensure_ascii=True,
                )
                + "\n"
            )

    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return pred_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default="data/downloads/models/Qwen2.5-1.5B")
    parser.add_argument("--instruct-model", default="data/downloads/models/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--dataset", default="data/mmlu_pro_eval.jsonl")
    parser.add_argument("--fewshot-dataset", default="data/mmlu_pro_fewshot.jsonl")
    parser.add_argument("--n-shots", type=int, default=5)
    parser.add_argument("--output-dir", default="checkpoints/qwen25_15b_mmlu_pro")
    parser.add_argument("--merge-method", choices=["slerp", "linear"], default="linear")
    parser.add_argument("--lambdas", default="0,0.7,1")
    parser.add_argument("--limit", type=int, default=80)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    base_model = Path(args.base_model)
    instruct_model = Path(args.instruct_model)
    dataset = Path(args.dataset)
    if not base_model.exists() or not instruct_model.exists():
        raise FileNotFoundError("Missing local base/instruct model directories. Run scripts/download.sh first.")
    if not dataset.exists():
        raise FileNotFoundError(f"Missing evaluation dataset {dataset}. Run scripts/download.sh first.")
    fewshot_path = Path(args.fewshot_dataset) if args.fewshot_dataset else None
    if args.n_shots > 0 and (fewshot_path is None or not fewshot_path.exists()):
        raise FileNotFoundError(
            f"Missing few-shot dataset {fewshot_path}. Run scripts/download.sh first or pass --n-shots 0."
        )

    tokenizer = AutoTokenizer.from_pretrained(instruct_model, local_files_only=True)
    examples = load_examples(dataset, args.limit)
    fewshot_by_category = load_fewshot_by_category(fewshot_path, args.n_shots)
    device = torch.device(args.device)
    lambdas = [float(item) for item in args.lambdas.split(",") if item.strip()]
    paths = [run_for_lambda(args, tokenizer, examples, fewshot_by_category, lam, device) for lam in lambdas]

    manifest = {
        "experiment": f"qwen25_15b_mmlu_pro_{args.merge_method}",
        "merge_method": args.merge_method,
        "dataset": str(dataset),
        "base_model": str(base_model),
        "instruct_model": str(instruct_model),
        "fewshot_dataset": str(fewshot_path) if fewshot_path else "",
        "n_shots": args.n_shots,
        "prediction_files": [
            {
                "path": str(path),
                "method": method_name_for_lambda(args.merge_method, lam),
            }
            for path, lam in zip(paths, lambdas)
        ],
    }
    manifest_path = Path(args.output_dir) / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote predictions and manifest to {Path(args.output_dir)}")


if __name__ == "__main__":
    main()
