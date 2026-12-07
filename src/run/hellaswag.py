# Score GPT-2 models on HellaSwag: 10,042 validation questions, each the start of a scene plus four possible endings,
# only one of which makes sense. Neither my models (FineWeb-Edu) nor OpenAI's (WebText) trained on it, so unlike the
# held-out FineWeb-Edu loss in compare_to_openai.py, this test favors nobody. Random guessing scores 25%.
#
# How a model "answers": it reads the context followed by each ending, and the ending whose tokens it finds most
# likely is its pick. Two ways to count "most likely", both reported:
#   acc       lowest TOTAL loss over the ending's tokens (favors short endings)
#   acc_norm  lowest AVERAGE loss per ending token (the usual headline number for GPT-2-sized models)
# This is the same scoring as Karpathy's build-nanogpt / llm.c, so the numbers line up with theirs.
#
#   HF_HUB_DISABLE_TELEMETRY=1 hf download Rowan/hellaswag --repo-type dataset --local-dir src/run/data/hellaswag
#   PYTHONPATH=src python src/run/hellaswag.py                          # all four models
#   PYTHONPATH=src python src/run/hellaswag.py --models openai-small --limit 500
#
# Everything is read from disk: the data from src/run/data/hellaswag/ (the download above, needed once),
# OpenAI's weights and the tokenizer from the local Hugging Face cache. Hugging Face is put in
# offline mode before it's imported, so a run makes no network calls.

import os
os.environ["HF_HUB_OFFLINE"] = "1"                       # use only what's already downloaded, whatever the shell says
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import argparse
import json
import time
from pathlib import Path

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from gpt2.checkpoint import load_checkpoint
from gpt2.from_hf import load_gpt2
from gpt2.train.device import pick_device

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
DATA = HERE / "data" / "hellaswag" / "data" / "validation-00000-of-00001.parquet"   # where the download puts it
CHECKPOINTS = HERE.parent / "checkpoints"

# name -> how to load it. Mine are the published runs (the ones on Hugging Face and in the blog posts).
MODELS = {
    "mine-small":    ("checkpoint", CHECKPOINTS / "gpt2-run" / "best.pt"),
    "mine-medium":   ("checkpoint", CHECKPOINTS / "gpt2-medium-snapshots" / "best.pt"),
    "openai-small":  ("openai", "gpt2"),
    "openai-medium": ("openai", "gpt2-medium"),
}


def load_model(name, device):
    kind, where = MODELS[name]
    model = load_checkpoint(where, device) if kind == "checkpoint" else load_gpt2(where).to(device)
    model.eval()
    return model


def load_questions(limit=None):
    rows = pq.read_table(DATA).to_pylist()
    return rows[:limit] if limit else rows


def encode(tokenizer, question):
    """Token ids for the context, and for each of the four endings (with the space that joins them)."""
    context = tokenizer.encode(question["ctx"])
    endings = [tokenizer.encode(" " + ending) for ending in question["endings"]]
    return context, endings


@torch.no_grad()
def score_batch(model, batch, device):
    """batch: a list of (context ids, [4 ending ids]). Returns, per question, the four endings' total and average loss."""
    rows, masks = [], []
    for context, endings in batch:
        for ending in endings:
            rows.append(context + ending)
            masks.append([0] * len(context) + [1] * len(ending))      # 1 = an ending token, the ones that count
    # round the width up to a multiple of 32: on Apple's GPU, every new input shape adds to a cache that's never freed,
    # and with a different width per batch that grew to 16 GB in 6,000 questions. Rounded, there are only 6 shapes.
    width = -(-max(len(r) for r in rows) // 32) * 32
    # pad on the right: the model only looks backwards, so padding after a row can't change that row's losses
    ids = torch.tensor([r + [0] * (width - len(r)) for r in rows], device=device)
    mask = torch.tensor([m + [0] * (width - len(m)) for m in masks], device=device, dtype=torch.float32)

    logits, _ = model(ids)
    # the logits at position t predict the token at t + 1
    losses = F.cross_entropy(logits[:, :-1].transpose(1, 2), ids[:, 1:], reduction="none")    # (rows, width - 1)
    mask = mask[:, 1:]
    total = (losses * mask).sum(dim=1)
    average = total / mask.sum(dim=1)
    return total.view(-1, 4).cpu(), average.view(-1, 4).cpu()


def evaluate(name, questions, encoded, device, batch_size):
    model = load_model(name, device)
    picks_total, picks_average = [], []
    start = time.time()
    for i in range(0, len(encoded), batch_size):
        total, average = score_batch(model, encoded[i:i + batch_size], device)
        picks_total += total.argmin(dim=1).tolist()
        picks_average += average.argmin(dim=1).tolist()
        done = i + len(total)
        if done % (batch_size * 50) == 0 or done == len(encoded):
            labels = [int(q["label"]) for q in questions[:done]]
            acc_norm = sum(p == l for p, l in zip(picks_average, labels)) / done
            print(f"  {name}: {done:>6,}/{len(encoded):,}  acc_norm so far {acc_norm:.4f}  ({time.time() - start:.0f} s)",
                  flush=True)
    labels = [int(q["label"]) for q in questions]
    n = len(labels)
    result = {
        "model": name,
        "questions": n,
        "acc": sum(p == l for p, l in zip(picks_total, labels)) / n,
        "acc_norm": sum(p == l for p, l in zip(picks_average, labels)) / n,
        "seconds": round(time.time() - start, 1),
        "picks_acc": picks_total,           # every question's pick, to compare models question by question later
        "picks_acc_norm": picks_average,
    }
    del model
    if device == "mps":
        torch.mps.empty_cache()
    return result


def main(args):
    device = pick_device()
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    questions = load_questions(args.limit)
    encoded = [encode(tokenizer, q) for q in questions]
    print(f"{len(questions):,} HellaSwag validation questions on {device}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    results = json.loads(out.read_text()) if out.exists() else {}
    for name in args.models:
        result = evaluate(name, questions, encoded, device, args.batch_size)
        results[f"{name}@{len(questions)}"] = result
        out.write_text(json.dumps(results, indent=1))         # saved after each model, so a stop loses at most one
        print(f"{name}: acc {result['acc']:.4f}  acc_norm {result['acc_norm']:.4f}  ({result['seconds']} s)\n")

    print(f"{'model':<16}{'acc':>8}{'acc_norm':>10}")
    for name in args.models:
        r = results[f"{name}@{len(questions)}"]
        print(f"{name:<16}{r['acc']:>8.2%}{r['acc_norm']:>10.2%}")
    print(f"\nresults -> {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    parser.add_argument("--limit", type=int, default=None, help="score only the first N questions (a quick test)")
    parser.add_argument("--batch-size", type=int, default=8, help="questions per forward pass (x4 rows)")
    parser.add_argument("--out", default=str(REPO / "analysis" / "hellaswag" / "results.json"))
    main(parser.parse_args())
