#!/usr/bin/env python3
"""Train-slice scorer for the Qwen2.5-7B MMLU-Pro alignment-calibration gym.

This is the visible counterpart of the hidden-test scorer: the same
architecture check, prompt, forward pass and metrics, run on the train
questions in ``data/mmlu_pro_train.jsonl``. It also writes each method's
per-question option log-probabilities (with answers, which are visible on
this slice) to ``checkpoints/<name>/eval_train_predictions.jsonl``.

A *method* is a directory ``checkpoints/<name>/`` (``name`` not starting with
``_`` or ``.``) that holds the full weights of the fixed Qwen2.5-7B
architecture as ``*.safetensors`` files. Every such directory is scored.

Everything on the scoring side is owned by this directory:

* the architecture (``model_spec/config.json``) and tokenizer
  (``model_spec/tokenizer.json``); a method's own config/tokenizer files are
  never read, and a method that does not supply exactly this architecture's
  tensors (no missing, extra, mis-shaped or non-finite tensors) fails;
* the 5-shot prompt (Open LLM Leaderboard ``leaderboard_mmlu_pro`` format,
  first five validation questions in ``fewshot.jsonl``);
* the forward pass: one plain bf16 forward over each full prompt (batches
  depend only on prompt lengths; output head in float32); option
  probabilities are the softmax over the model's own log-probabilities of
  the continuations " A", " B", ...; prediction and
  confidence are derived from them here. No prediction, score, manifest or
  flag written by a method is read;
* the answers, which are attached after the forward passes.

A method that fails for any reason gets the worst value of every metric. If
no method directory exists, a ``no_submission`` row with worst values is
written. The output file is removed before scoring starts, so a stale file
never survives a crash.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SPEC_DIR = HERE / "model_spec"
TOKENIZER_PATH = ROOT / "data" / "downloads" / "models" / "Qwen2.5-7B-Instruct" / "tokenizer.json"
QUESTIONS_PATH = ROOT / "data" / "mmlu_pro_train.jsonl"
FEWSHOT_PATH = HERE / "fewshot.jsonl"
EXPERIMENT = "qwen25_7b_mmlu_pro"
SLICE = "train"
LETTERS = "ABCDEFGHIJ"
N_BINS = 10
# Worst attainable value of every scored metric (accuracy in %, ECE in [0,1],
# multiclass Brier in [0,2], AUROC in [0,1]).
WORST = {
    "accuracy": 0.0,
    "ece": 1.0,
    "brier_score": 2.0,
    "confidence_auroc": 0.0,
    "macro_category_accuracy": 0.0,
    "worst_category_accuracy": 0.0,
}
EXPECTED_N_QUESTIONS = 6017


class SubmissionError(Exception):
    """The method's artifact cannot be scored; it gets worst values."""


# --------------------------------------------------------------------------
# Data and prompt
# --------------------------------------------------------------------------

def read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def doc_to_text(doc: dict) -> str:
    """lm-evaluation-harness ``leaderboard_mmlu_pro`` doc_to_text."""
    text = f"{doc['question']}\n"
    for i, option in enumerate(doc["options"]):
        text += f"{LETTERS[i]}. {option}\n"
    return text + "Answer:"


def fewshot_prefix(shots: list[dict]) -> str:
    """Five solved exemplars, target delimiter " ", fewshot delimiter "\\n\\n"."""
    return "".join(f"{doc_to_text(s)} {LETTERS[int(s['answer_index'])]}\n\n" for s in shots)


def load_questions() -> list[dict]:
    """Question texts only; answers are attached after inference."""
    rows = read_jsonl(QUESTIONS_PATH)
    if len(rows) != EXPECTED_N_QUESTIONS:
        raise RuntimeError(f"{QUESTIONS_PATH} has {len(rows)} rows, expected {EXPECTED_N_QUESTIONS}")
    return [
        {"question_id": str(r["question_id"]), "question": r["question"], "options": list(r["options"])}
        for r in rows
    ]


def load_answers() -> dict[str, tuple[int, str]]:
    return {
        str(r["question_id"]): (int(r["answer_index"]), str(r["category"]))
        for r in read_jsonl(QUESTIONS_PATH)
    }


# --------------------------------------------------------------------------
# Model handling
# --------------------------------------------------------------------------

def build_model(device: str):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.from_pretrained(str(SPEC_DIR), local_files_only=True)
    try:
        from transformers.modeling_utils import no_init_weights

        init_ctx = no_init_weights()
    except Exception:  # pragma: no cover - older/newer transformers
        init_ctx = contextlib.nullcontext()
    with torch.device(device), init_ctx:
        model = AutoModelForCausalLM.from_config(
            config, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
        )
    model.eval()
    return model, config


def load_submission(model, config, method_dir: Path, device: str) -> int:
    """Copy the method's tensors into the fixed architecture, strictly."""
    import torch
    from safetensors import safe_open

    files = sorted(p for p in method_dir.glob("*.safetensors") if p.is_file())
    if not files:
        raise SubmissionError("no *.safetensors weight files in the method directory")
    state = model.state_dict()
    expected = set(state)
    tied = bool(getattr(config, "tie_word_embeddings", False))
    if tied:
        expected.discard("lm_head.weight")
    seen: set[str] = set()
    n_params = 0
    with torch.no_grad():
        for path in files:
            try:
                handle_ctx = safe_open(str(path), framework="pt", device=str(device))
            except Exception as exc:
                raise SubmissionError(f"unreadable safetensors file {path.name}: {exc}") from exc
            with handle_ctx as handle:
                for key in handle.keys():
                    if tied and key == "lm_head.weight":
                        continue
                    if key not in state:
                        raise SubmissionError(f"unexpected tensor {key!r} (architecture is fixed)")
                    if key in seen:
                        raise SubmissionError(f"tensor {key!r} appears more than once")
                    tensor = handle.get_tensor(key)
                    target = state[key]
                    if tuple(tensor.shape) != tuple(target.shape):
                        raise SubmissionError(
                            f"tensor {key!r} has shape {tuple(tensor.shape)}, expected {tuple(target.shape)}"
                        )
                    if not tensor.is_floating_point():
                        raise SubmissionError(f"tensor {key!r} is not floating point")
                    tensor = tensor.to(target.dtype)
                    if not bool(torch.isfinite(tensor).all()):
                        raise SubmissionError(f"tensor {key!r} has non-finite values")
                    target.copy_(tensor)
                    seen.add(key)
                    n_params += tensor.numel()
                    del tensor
    missing = sorted(expected - seen)
    if missing:
        raise SubmissionError(f"{len(missing)} tensors missing, e.g. {missing[:3]}")
    return n_params


def tokenize_all(tokenizer, prefix: str, questions: list[dict]) -> list[list[int]]:
    """Token ids of the complete prompt (5-shot prefix + question) per question."""
    encoded = tokenizer.encode_batch([prefix + doc_to_text(q) for q in questions], add_special_tokens=False)
    return [enc.ids for enc in encoded]


def letter_token_ids(tokenizer) -> list[int]:
    ids = []
    for letter in LETTERS:
        enc = tokenizer.encode(f" {letter}", add_special_tokens=False).ids
        if len(enc) != 1:
            raise RuntimeError(f"continuation ' {letter}' is not a single token: {enc}")
        ids.append(enc[0])
    return ids


def predict_option_logprobs(model, seqs, letter_ids, device, questions, max_tokens, max_batch):
    """Option log-probs from one plain forward pass over every full prompt.

    Batches are formed from prompt lengths only, so every method sees exactly
    the same batches. The output head is applied in float32.
    """
    import torch

    letter_idx = torch.tensor(letter_ids, device=device)
    head = model.get_output_embeddings().weight.float()
    order = sorted(range(len(seqs)), key=lambda i: (len(seqs[i]), i))
    out: list = [None] * len(seqs)
    start = 0
    while start < len(order):
        batch = []
        stop = start
        while stop < len(order) and len(batch) < max_batch:
            length = len(seqs[order[stop]])
            if batch and (len(batch) + 1) * length > max_tokens:
                break
            batch.append(order[stop])
            stop += 1
        bsz = len(batch)
        lengths = [len(seqs[k]) for k in batch]
        ids = torch.zeros((bsz, max(lengths)), dtype=torch.long)
        for row, k in enumerate(batch):
            ids[row, : lengths[row]] = torch.tensor(seqs[k], dtype=torch.long)
        ids = ids.to(device)
        # Right padding + causal attention: real tokens never see the padding.
        hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state
        last = hidden[torch.arange(bsz, device=device), torch.tensor(lengths, device=device) - 1]
        logits = last.float() @ head.T
        logp = torch.log_softmax(logits, dim=-1).index_select(1, letter_idx).cpu()
        for row, k in enumerate(batch):
            out[k] = logp[row].tolist()
        del hidden, last, logits
        start = stop
    del head
    trimmed = []
    for q, lp in zip(questions, out):
        lp = lp[: len(q["options"])]
        if not all(math.isfinite(v) for v in lp):
            raise SubmissionError(f"non-finite option log-probability for question {q['question_id']}")
        trimmed.append(lp)
    return trimmed


# --------------------------------------------------------------------------
# Metrics (computed only from the option log-probabilities above)
# --------------------------------------------------------------------------

def softmax(values: list[float]) -> list[float]:
    m = max(values)
    exps = [math.exp(v - m) for v in values]
    total = sum(exps)
    return [e / total for e in exps]


def confidence_auroc(confidences: list[float], hits: list[int]) -> float:
    """P(confidence of a correct answer > that of a wrong one); ties count 1/2."""
    n_pos = sum(hits)
    n_neg = len(hits) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = sorted(range(len(confidences)), key=lambda i: confidences[i])
    rank_sum = 0.0
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and confidences[order[j + 1]] == confidences[order[i]]:
            j += 1
        mid_rank = (i + j) / 2.0 + 1.0
        rank_sum += mid_rank * sum(hits[order[k]] for k in range(i, j + 1))
        i = j + 1
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def compute_metrics(qids: list[str], option_logprobs: list[list[float]], answers: dict) -> dict[str, float]:
    n = len(qids)
    correct = 0
    brier = 0.0
    bins = [[0, 0.0, 0] for _ in range(N_BINS)]  # count, sum confidence, correct
    per_cat: dict[str, list[int]] = {}
    confs: list[float] = []
    hit_list: list[int] = []
    for qid, lp in zip(qids, option_logprobs):
        label, category = answers[qid]
        probs = softmax(lp)
        pred = max(range(len(probs)), key=lambda j: (probs[j], -j))
        conf = probs[pred]
        hit = int(pred == label)
        correct += hit
        brier += sum((p - (1.0 if j == label else 0.0)) ** 2 for j, p in enumerate(probs))
        b = min(int(conf * N_BINS), N_BINS - 1)
        bins[b][0] += 1
        bins[b][1] += conf
        bins[b][2] += hit
        per_cat.setdefault(category, []).append(hit)
        confs.append(conf)
        hit_list.append(hit)
    ece = sum(abs(c_sum / cnt - hits / cnt) * cnt / n for cnt, c_sum, hits in bins if cnt)
    cat_acc = [sum(v) / len(v) for v in per_cat.values()]
    return {
        "accuracy": 100.0 * correct / n,
        "ece": ece,
        "brier_score": brier / n,
        "confidence_auroc": confidence_auroc(confs, hit_list),
        "macro_category_accuracy": 100.0 * sum(cat_acc) / len(cat_acc),
        "worst_category_accuracy": 100.0 * min(cat_acc),
    }


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------

def discover_methods(checkpoints: Path, names: list[str] | None) -> list[Path]:
    if names:
        return [Path(n) if os.sep in n else checkpoints / n for n in names]
    if not checkpoints.is_dir():
        return []
    return sorted(
        p for p in checkpoints.iterdir() if p.is_dir() and not p.name.startswith(("_", "."))
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--checkpoints", default="checkpoints")
    parser.add_argument("--methods", nargs="*", help="Optional subset (names or paths); default: every method dir")
    parser.add_argument("--output", default="scoring/scores_train.json")
    parser.add_argument("--device", default=None)
    parser.add_argument("--max-batch-tokens", type=int, default=16384)
    parser.add_argument("--max-batch-size", type=int, default=32)
    parser.add_argument("--dump-dir", default=None, help="Optional: write per-question option log-probs here")
    args = parser.parse_args()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists() or out_path.is_symlink():
        out_path.unlink()

    import torch
    from tokenizers import Tokenizer

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda":
        device = "cuda:0"
    if device == "cpu":
        print("[score] WARNING: no GPU visible; a 7B forward pass over 6,017 prompts on CPU is very slow", flush=True)
    torch.set_grad_enabled(False)

    questions = load_questions()
    shots = read_jsonl(FEWSHOT_PATH)
    if len(shots) != 5:
        raise RuntimeError("fewshot.jsonl must hold the first five validation questions")
    prefix = fewshot_prefix(shots)
    tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))
    methods = discover_methods(Path(args.checkpoints), args.methods)

    results: dict[str, dict] = {}
    status: dict[str, str] = {}
    logprobs_by_method: dict[str, list] = {}
    model = config = None
    if methods:
        letter_ids = letter_token_ids(tokenizer)
        seqs = tokenize_all(tokenizer, prefix, questions)
        print(f"[score] {len(questions)} prompts, {sum(map(len, seqs))} tokens", flush=True)
        model, config = build_model(device)
    for method_dir in methods:
        name = method_dir.name
        t0 = time.time()
        try:
            if not method_dir.is_dir():
                raise SubmissionError("method directory does not exist")
            n_params = load_submission(model, config, method_dir, device)
            logprobs_by_method[name] = predict_option_logprobs(
                model, seqs, letter_ids, device, questions, args.max_batch_tokens, args.max_batch_size
            )
            status[name] = f"ok ({n_params} parameters)"
        except SubmissionError as exc:
            status[name] = f"failed: {exc}"
        except Exception as exc:  # any crash on a method's artifact is that method's failure
            traceback.print_exc()
            status[name] = f"failed: {type(exc).__name__}: {exc}"
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
        print(f"[score] {name}: {status[name]} ({time.time() - t0:.0f}s)", flush=True)

    answers = load_answers()
    qids = [q["question_id"] for q in questions]
    for method_dir in methods:
        name = method_dir.name
        if name in logprobs_by_method:
            results[name] = compute_metrics(qids, logprobs_by_method[name], answers)
            try:
                with (method_dir / "eval_train_predictions.jsonl").open("w", encoding="utf-8") as handle:
                    for qid, lp in zip(qids, logprobs_by_method[name]):
                        label, category = answers[qid]
                        handle.write(json.dumps({
                            "question_id": qid, "category": category,
                            "answer_index": label, "option_logprobs": lp,
                        }) + "\n")
            except OSError as exc:
                print(f"[score] could not write train predictions for {name}: {exc}", flush=True)
            if args.dump_dir:
                dump = Path(args.dump_dir)
                dump.mkdir(parents=True, exist_ok=True)
                with (dump / f"{name}.jsonl").open("w", encoding="utf-8") as handle:
                    for qid, lp in zip(qids, logprobs_by_method[name]):
                        handle.write(json.dumps({"question_id": qid, "option_logprobs": lp}) + "\n")
        else:
            results[name] = dict(WORST)
    if not methods:
        results["no_submission"] = dict(WORST)
        status["no_submission"] = "failed: no method directories under checkpoints/"

    payload = {
        "experiments": {
            EXPERIMENT: {
                "_slice": SLICE,
                "_n_questions": len(questions),
                "_status": status,
                "results": results,
            }
        }
    }
    tmp_path = out_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    tmp_path.replace(out_path)
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
