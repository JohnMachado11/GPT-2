# Tokenize FineWeb-Edu ONCE into uint16 shard files (train_*.bin + val_*.bin), for training on data too
# big for memory. (Your own .txt files don't need this: train_on_text.py makes their shards itself.)
#
#   # all of it -- ~10B tokens (~20 GB of shards) -> src/run/shards/fineweb/
#   .venv/bin/python src/run/prepare_data.py
#
#   # quick check first -- 10M tokens (well under a minute) in small shards, in a separate folder
#   .venv/bin/python src/run/prepare_data.py --max-tokens 1e7 --shard-size 2500000 --out src/run/shards/fineweb-check
#
#   # GPT-2 large needs more than the 10B sample has: all of it, then pages from the 100B sample, up to 20 x its
#   # parameters in train tokens. (XL: --train-tokens 31152224000 --out .../fineweb-xl. Its pages from the 100B
#   # sample start with exactly large's: the 100B sample is always read in the same order.)
#   .venv/bin/python src/run/prepare_data.py --train-tokens 15480601600 --out src/run/shards/fineweb-large
#
# The split is 99/1: every 100th web page goes to val, whole (about 100M val tokens out of 10B). With
# --train-tokens, val stays exactly that (the 10B sample's); the pages added from the 100B sample all go to train,
# skipping those the 10B sample has (its page ids are saved in sample-10BT-ids.txt, next to the shards).
# Interrupted (a disconnect, Ctrl-C, an error)? Run the SAME command again: it picks up from the last
# finished train shard and ends with exactly the shards an uninterrupted run would have written. (A resume
# can be quiet for a few minutes first: it re-reads part of a FineWeb file to find its place.)
# Finished? Running it once more, from a new session, checks that every file is there in full (on Google
# Drive, the last ones can still be uploading when Colab disconnects) and redoes the end if one isn't --
# then it removes the checkpoints it kept for that.
# Run with --help to see every option.

import argparse
import errno
import math
import multiprocessing.util
import os
import signal
import sys
import traceback
from pathlib import Path

from datasets import load_dataset
from transformers import AutoTokenizer
from transformers import logging as transformers_logging

from gpt2.train.resumable_prep import Checkpoints, remove_checkpoints, resume_point
from gpt2.train.shards import PrepRefused, is_finished_build_of, prepare, read_json


here = Path(__file__).parent
# FineWeb-Edu on Hugging Face: https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu
# One exact version of it, so a prep resumed days later -- after a new release -- reads the same pages.
# Its 10B-token sample, at this version:
# https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9/sample/10BT
REVISION = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"
SOURCE = f"HuggingFaceFW/fineweb-edu sample-10BT @ {REVISION}"
SOURCE_WITH_100BT = f"HuggingFaceFW/fineweb-edu sample-10BT, then sample-100BT's other pages @ {REVISION}"
# What a prep of the whole 10B sample ends with (measured by the small and medium preps, see
# analysis/gpt2-medium-runpod/logs/prep.log). --train-tokens relies on them: after the 10B sample, val has
# VAL_TOKENS_10BT and train TRAIN_TOKENS_10BT, so train is topped up to the wanted size from the 100B sample.
TRAIN_TOKENS_10BT = 9_854_302_149
VAL_TOKENS_10BT = 99_687_195
PAGES_10BT = 9_672_101      # its number of pages (measured; every id is unique)
# Val gets smaller shards than train: its half-filled buffer is saved with every checkpoint, and val fills
# slowly (1% of the pages), so a 100M-token val buffer would mean copying up to 200 MB at each checkpoint.
VAL_SHARD_SIZE = 10_000_000


def open_sample(name, **options):
    # FineWeb-Edu's sample-10BT or sample-100BT, streamed: rows arrive as you read them, so nothing is downloaded
    # up front -- and the stream can say where it is, so an interrupted prep restarts it right there
    return load_dataset("HuggingFaceFW/fineweb-edu", name=name, split="train", streaming=True, revision=REVISION,
                        **options)


def ids_in_10bt(out_dir):
    # Every page id of sample-10BT, from sample-10BT-ids.txt in the prep folder. The first time, the file is
    # written from the stream, which downloads the whole sample again (columns=["id"] doesn't skip the page
    # texts): measured, 26.8 GB and 22 minutes on a home connection (likely faster on a pod). A resume then reads
    # the file, and it stays with the shards when the prep is done.
    path = out_dir / "sample-10BT-ids.txt"
    if not path.exists():
        print("reading the page ids of sample-10BT (the whole sample is downloaded again, ~27 GB, about 20 minutes "
              "on a home connection) ...")
        temporary = path.with_name(path.name + ".tmp")      # the whole file or nothing, as write_json does
        with open(temporary, "w") as file:
            file.writelines(row["id"] + "\n" for row in open_sample("sample-10BT", columns=["id"]))
        os.replace(temporary, path)
    # every line that ends in "\n" (a file cut off mid-line loses its last, partial id, and fails the count)
    ids = set(path.read_text().split("\n")[:-1])      # about 1.6 GB of memory at the peak
    if len(ids) != PAGES_10BT:
        raise PrepRefused(f"{path} has {len(ids):,} ids, not {PAGES_10BT:,} (cut short? Google Drive hadn't "
                          f"finished uploading?) -- delete that file and run the same command again")
    return ids


def pages_not_in_10bt(rows, out_dir, counts):
    # The 100B sample's page texts, minus the pages the 10B sample already has (it was drawn from the 100B one,
    # so about 1 page in 10 repeats -- and the 10B sample's val pages must stay out of train). The ids are
    # only got when the prep reaches this point, so a prep that stops inside the 10B sample never gets them.
    # counts: {"read": ..., "skipped": ...}, updated as pages go by
    ids = ids_in_10bt(out_dir)
    print(f"  {len(ids):,} page ids of sample-10BT -- now reading sample-100BT, skipping those pages")
    for row in rows:
        counts["read"] += 1
        if row["id"] in ids:
            counts["skipped"] += 1
        else:
            yield row["text"]


def main(args):
    out_dir = Path(args.out)
    if args.shard_size < 1:
        raise PrepRefused(f"--shard-size must be at least 1, got {args.shard_size}")
    if args.max_tokens is not None and not 1 <= args.max_tokens < math.inf:      # (also catches nan)
        raise PrepRefused(f"--max-tokens must be a number of at least 1, got {args.max_tokens}")
    max_tokens = args.max_tokens
    if args.train_tokens is not None:
        if max_tokens is not None:
            raise PrepRefused("--train-tokens and --max-tokens can't be used together -- --max-tokens is for a "
                              "smaller prep than the whole 10B sample")
        if not TRAIN_TOKENS_10BT < args.train_tokens < math.inf:        # (also catches nan)
            raise PrepRefused(f"--train-tokens must be a number above {TRAIN_TOKENS_10BT:,}, got {args.train_tokens} "
                              f"-- sample-10BT alone already has that many (use --max-tokens for a smaller prep)")
        max_tokens = args.train_tokens + VAL_TOKENS_10BT      # val is the 10B sample's alone, so train gets the rest
    settings = {"source": SOURCE if args.train_tokens is None else SOURCE_WITH_100BT,
                "train_fraction": 0.99, "whole_documents": True,    # many short web pages: every 100th to val, whole
                "shard_size": args.shard_size, "val_shard_size": VAL_SHARD_SIZE,
                "max_tokens": int(max_tokens) if max_tokens is not None else None}

    # 1. finished before? Then just check that every file is there
    info = read_json(out_dir / "info.json")
    if info is not None:
        found = {key: info.get(key) for key in settings}
        if found != settings:
            raise PrepRefused(f"{out_dir} holds a finished prep made with different settings ({found}) -- "
                              f"choose another --out, or delete it")
        if is_finished_build_of(out_dir, settings):
            remove_checkpoints(out_dir)
            print(f"{out_dir} is a finished prep, and every file is there in full -- nothing to do")
            return

    # 2. where to start: fresh, or from the newest complete checkpoint
    checkpoint = resume_point(out_dir, settings)

    # 3. it says it's finished, but a file is missing or short: redo the end from the kept checkpoint
    if info is not None:
        if checkpoint is None:
            raise PrepRefused(f"{out_dir} is missing files, and has no checkpoint to redo them from -- delete it "
                              f"and start again")
        print(f"{out_dir} says it's finished, but a file is missing or short (Google Drive hadn't finished "
              f"uploading?) -- redoing the end of the prep")

    transformers_logging.set_verbosity_error()      # hide the harmless ">1024 tokens" warning
    tokenizer = AutoTokenizer.from_pretrained("gpt2")

    page_counts = {"read": 0, "skipped": 0}        # sample-100BT pages, counted by pages_not_in_10bt
    rows = open_sample("sample-10BT")
    documents = (row["text"] for row in rows)
    # a checkpoint saves where the stream is: as before for the 10B sample alone (so older preps still resume),
    # or where each of the two samples is
    if args.train_tokens is None:
        stream_position, extra_documents = rows.state_dict, ()
    else:
        more_rows = open_sample("sample-100BT")
        extra_documents = pages_not_in_10bt(more_rows, out_dir, page_counts)
        stream_position = lambda: {"sample-10BT": rows.state_dict(), "sample-100BT": more_rows.state_dict()}
    if checkpoint is not None:
        if args.train_tokens is None:
            rows.load_state_dict(checkpoint["stream"])
        else:
            rows.load_state_dict(checkpoint["stream"]["sample-10BT"])
            more_rows.load_state_dict(checkpoint["stream"]["sample-100BT"])
        print(f"resuming {out_dir} after {checkpoint['documents_done']:,} pages "
              f"({checkpoint['train']['shard_index']} train shards were already written)")

    train, val = prepare(documents, tokenizer, out_dir, **settings, extra_documents=extra_documents,
                         checkpoints=Checkpoints(out_dir, stream_position, resume_from=checkpoint))

    print(f"\ndone -> {out_dir}")
    print(f"  train: {train.total_tokens:,} tokens in {train.shard_index} shard(s)")
    print(f"  val:   {val.total_tokens:,} tokens in {val.shard_index} shard(s)")
    if page_counts["read"]:
        read, skipped = page_counts["read"], page_counts["skipped"]
        print(f"  sample-100BT: {read:,} pages read, {skipped:,} skipped ({skipped / read:.2%}) -- already in "
              f"sample-10BT" + (" (counted since this run started)" if checkpoint is not None else ""))
    if args.train_tokens is not None and train.total_tokens != int(args.train_tokens):
        print(f"WARNING: wanted {int(args.train_tokens):,} train tokens, got {train.total_tokens:,} -- sample-10BT "
              f"didn't come out as measured ({TRAIN_TOKENS_10BT:,} train, {VAL_TOKENS_10BT:,} val), or "
              f"sample-100BT ran out of pages")
    print("(on Google Drive: after drive.flush_and_unmount(), or from a new session, run the same command "
          "once more to check every file arrived)")


def stop_message(error):
    # what to say when prep stops early
    if isinstance(error, PrepRefused):              # something a rerun can't fix: the message says what to do
        return f"prep refused: {error}"
    if isinstance(error, OSError) and error.errno in (errno.ENOSPC, errno.EDQUOT):
        return ("prep stopped: out of disk space (on Google Drive: storage is full -- empty its Trash too). "
                "Free some, then run the same command again to pick up from the last finished train shard")
    return "prep stopped -- run the same command again to pick up from the last finished train shard"


def quit_now(exit_code):
    # Quit at once, without waiting for background threads. When prep stops before the end of FineWeb (a
    # token budget, an error, Ctrl-C), the streaming library is still downloading in a background thread,
    # and a normal exit waits on it forever. Before that, the cleanup a normal exit would do (without it,
    # Python warns about a "leaked semaphore"). The finally makes sure the exit happens no matter what --
    # a second Ctrl-C, or output that can't be flushed because its reader went away.
    try:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        multiprocessing.util._run_finalizers()
        sys.stdout.flush()
        sys.stderr.flush()
    finally:
        os._exit(exit_code)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tokenize FineWeb-Edu once and save it as uint16 shard files.")
    parser.add_argument("--out", default=str(here / "shards" / "fineweb"), help="where to write the shard files")
    parser.add_argument("--shard-size", type=int, default=100_000_000, help="tokens per train shard")
    parser.add_argument("--max-tokens", type=float, default=None, help="token budget, e.g. 2.5e9 (default: everything)")
    parser.add_argument("--train-tokens", type=float, default=None,
                        help="train tokens wanted, e.g. 15480601600: all of sample-10BT, then pages from sample-100BT "
                             "(for more than the 10B sample has; not with --max-tokens)")
    args = parser.parse_args()

    exit_code = 1
    try:
        main(args)
        exit_code = 0
    except BaseException as error:          # a refusal, or an interruption: a dropped connection, Ctrl-C, a bug
        if not isinstance(error, PrepRefused):
            traceback.print_exc()
        print(f"\n{stop_message(error)}", file=sys.stderr)
    finally:
        quit_now(exit_code)
