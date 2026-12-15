import argparse
import errno
import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import datasets
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from transformers import AutoTokenizer

from gpt2.train.resumable_prep import Checkpoints, remove_checkpoints, resume_point
from gpt2.train.shards import PrepRefused, ShardWriter, prepare, shard_paths, text_shards


TOKENIZER = AutoTokenizer.from_pretrained("gpt2")
SRC = Path(__file__).parents[1]


def file_hashes(out):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.iterdir())}


def data_files(out):
    # the shards and info.json -- what training reads -- leaving out the kept checkpoints
    return {name: digest for name, digest in file_hashes(out).items() if not name.startswith(("checkpoint", "buffer_"))}


# ---------- an interrupted prep resumes, and ends exactly as an uninterrupted one would ----------

PAGES = [f"Web page {i} says the Martians landed near town number {i * 7}." for i in range(3500)]   # 4 batches


class Stream:
    # a stand-in for FineWeb's stream: it can say where it is and restart from there
    def __init__(self, pages, disconnect_after=None):
        self.pages, self.position, self.disconnect_after = pages, 0, disconnect_after

    def __iter__(self):
        while self.position < len(self.pages):
            if self.position == self.disconnect_after:
                raise KeyboardInterrupt("disconnected")
            self.position += 1
            yield self.pages[self.position - 1]

    def state_dict(self):
        return {"position": self.position}

    def load_state_dict(self, state):
        self.position = state["position"]


def settings(max_tokens=None, train_fraction=0.99, shard_size=1500, val_shard_size=40):
    return {"source": "pages", "train_fraction": train_fraction, "whole_documents": True,
            "shard_size": shard_size, "val_shard_size": val_shard_size, "max_tokens": max_tokens}


def prep(out, stream, resume_from=None, **options):
    return prepare(iter(stream), TOKENIZER, out, **settings(**options),
                   checkpoints=Checkpoints(out, stream.state_dict, resume_from))


def resume(out, disconnect_after=None, **options):
    checkpoint = resume_point(out, settings(**options))
    stream = Stream(PAGES, disconnect_after)
    if checkpoint is not None:
        stream.load_state_dict(checkpoint["stream"])
    prep(out, stream, resume_from=checkpoint, **options)


@pytest.mark.parametrize("disconnect_after, options", [
    (0, {}), (50, {}), (999, {}), (1000, {}), (1001, {}), (2500, {}), (3499, {}),
    (300, {"max_tokens": 40_000}), (1500, {"max_tokens": 40_000}), (2100, {"max_tokens": 40_000}),  # ends at page 2,543
    # 1 page in 7 to val: the checkpoints (every 1,000 pages) don't fall on a multiple of 7, so a resume that
    # lost count of the pages would send the wrong ones to val
    (2500, {"train_fraction": 6 / 7}),
])
def test_an_interrupted_prep_resumes_to_exactly_the_same_files(tmp_path, disconnect_after, options):
    prep(tmp_path / "straight", Stream(PAGES), **options)
    with pytest.raises(KeyboardInterrupt):
        prep(tmp_path / "interrupted", Stream(PAGES, disconnect_after), **options)
    resume(tmp_path / "interrupted", **options)
    assert file_hashes(tmp_path / "interrupted") == file_hashes(tmp_path / "straight")


def test_checkpoints_advance_and_resume_starts_from_the_newest(tmp_path):
    # a checkpoint at the start, then after each batch of 1,000 pages that finished a train shard
    with pytest.raises(KeyboardInterrupt):
        prep(tmp_path / "out", Stream(PAGES, disconnect_after=2500))
    assert resume_point(tmp_path / "out", settings())["documents_done"] == 2000
    assert json.loads((tmp_path / "out" / "checkpoint.previous.json").read_text())["documents_done"] == 1000
    # only the two checkpoints' half-filled buffers are kept, not every one ever saved
    buffers = sorted(p.name for p in (tmp_path / "out").glob("buffer_*.bin"))
    named = sorted(json.loads((tmp_path / "out" / checkpoint_file).read_text())[name]["buffer_file"]
                   for checkpoint_file in ("checkpoint.json", "checkpoint.previous.json") for name in ("train", "val"))
    assert buffers == named


def test_a_checkpoint_is_saved_only_after_a_batch_that_finished_a_train_shard(tmp_path):
    # with 20,000-token train shards, the first batch of 1,000 pages (~16,000 train tokens) finishes none --
    # so no checkpoint after it: on FineWeb each one copies the half-filled buffers
    with pytest.raises(KeyboardInterrupt):
        prep(tmp_path / "out", Stream(PAGES, disconnect_after=1500), shard_size=20_000)
    assert resume_point(tmp_path / "out", settings(shard_size=20_000))["documents_done"] == 0


def test_a_kill_after_the_first_shard_but_before_its_checkpoint_still_resumes(tmp_path, monkeypatch):
    # the first shards are written partway through the first batch; the checkpoint comes at its end
    prep(tmp_path / "straight", Stream(PAGES))
    real_write = ShardWriter.write
    writes = []
    def write_then_die(self):
        real_write(self)
        writes.append(self.name)
        if len(writes) == 3:
            raise KeyboardInterrupt("killed")
    monkeypatch.setattr(ShardWriter, "write", write_then_die)
    with pytest.raises(KeyboardInterrupt):
        prep(tmp_path / "out", Stream(PAGES))
    monkeypatch.undo()
    assert list((tmp_path / "out").glob("train_0*.bin"))          # shards were written, but no checkpoint counts them
    resume(tmp_path / "out")
    assert file_hashes(tmp_path / "out") == file_hashes(tmp_path / "straight")


def test_a_finished_prep_keeps_its_last_checkpoints_until_removed(tmp_path):
    # on Google Drive the last files may not have arrived yet: the end must stay redoable until checked
    out = tmp_path / "out"
    prep(out, Stream(PAGES))
    assert (out / "info.json").exists() and (out / "checkpoint.json").exists()
    # the kept buffers can't be mistaken for shards, even by a plain "train_*.bin" search
    for name in ("train", "val"):
        assert sorted(out.glob(f"{name}_*.bin")) == shard_paths(out, name)
    (out / "info.json.tmp").write_text("{")                         # left by a kill mid-write
    remove_checkpoints(out)
    assert not [p for p in out.iterdir() if p.name.startswith(("checkpoint", "buffer_")) or p.suffix == ".tmp"]


def test_without_checkpoints_none_are_saved(tmp_path):
    # train_on_text's quick builds of .txt files never need resuming
    prepare(iter(PAGES), TOKENIZER, tmp_path / "out", train_fraction=0.99, whole_documents=True, shard_size=1500)
    assert not list((tmp_path / "out").glob("checkpoint*"))


def cut_newest_train_shard_short(out):
    # as if its upload to Google Drive never finished
    newest = json.loads((out / "checkpoint.json").read_text())
    shard = out / f"train_{newest['train']['shard_index'] - 1:06d}.bin"
    shard.write_bytes(shard.read_bytes()[:100])


def interrupted_prep_with(tmp_path, damage, **options):
    # a prep stopped after its checkpoints at pages 1,000 and 2,000, then damaged
    out = tmp_path / "interrupted"
    with pytest.raises(KeyboardInterrupt):
        prep(out, Stream(PAGES, disconnect_after=2500), **options)
    newest = json.loads((out / "checkpoint.json").read_text())
    if damage in ("newest shard", "everything"):
        cut_newest_train_shard_short(out)
    if damage == "everything":
        (out / json.loads((out / "checkpoint.previous.json").read_text())["val"]["buffer_file"]).unlink()
    if damage == "newest checkpoint file":
        (out / "checkpoint.json").write_text('{"settings": {"tr')        # cut off mid-write
    if damage == "newest checkpoint file, the wrong shape":
        (out / "checkpoint.json").write_text('{"settings": null}')
    if damage == "newest checkpoint file missing a part":
        del newest["train"]
        (out / "checkpoint.json").write_text(json.dumps(newest))
    if damage == "newest checkpoint file missing":
        (out / "checkpoint.json").unlink()                              # only the older one arrived
    if damage == "newest half-filled buffer":
        buffer_file = out / newest["val"]["buffer_file"]
        buffer_file.write_bytes(buffer_file.read_bytes()[:10])
    return out


@pytest.mark.parametrize("damage, options", [
    ("newest shard", {}), ("newest checkpoint file", {}), ("newest checkpoint file, the wrong shape", {}),
    ("newest checkpoint file missing a part", {}),
    ("newest checkpoint file missing", {}), ("newest half-filled buffer", {}),
    # FineWeb's proportions: val's shards are big, so val's shard number stays put from checkpoint to
    # checkpoint -- each checkpoint's buffer files must still be its own
    ("newest shard", {"val_shard_size": 10_000}),
])
def test_resume_falls_back_to_the_previous_checkpoint_when_the_newest_files_are_incomplete(tmp_path, damage, options):
    # a disconnect can stop the newest files from reaching the disk -- or Google Drive -- in full
    prep(tmp_path / "straight", Stream(PAGES), **options)
    out = interrupted_prep_with(tmp_path, damage, **options)
    resume(out, **options)
    assert file_hashes(out) == file_hashes(tmp_path / "straight")


@pytest.mark.parametrize("damage", ["newest shard", "newest checkpoint file"])
def test_after_falling_back_the_good_fallback_is_kept(tmp_path, damage):
    # resume past a damaged newest checkpoint, then get interrupted again right after the next checkpoint
    # with ITS newest shard incomplete: the older, good checkpoint must still be there to fall back to
    prep(tmp_path / "straight", Stream(PAGES))
    out = interrupted_prep_with(tmp_path, damage)
    with pytest.raises(KeyboardInterrupt):
        resume(out, disconnect_after=2500)
    cut_newest_train_shard_short(out)
    resume(out)
    assert file_hashes(out) == file_hashes(tmp_path / "straight")


def test_a_stale_incomplete_checkpoint_file_is_never_kept_as_the_fallback(tmp_path):
    # Google Drive can deliver an OLDER, incomplete copy of checkpoint.json. It's skipped on resume -- and
    # the next checkpoint must not make it the fallback, even though it counts fewer pages
    prep(tmp_path / "straight", Stream(PAGES))
    out = tmp_path / "out"
    with pytest.raises(KeyboardInterrupt):
        prep(out, Stream(PAGES, disconnect_after=2500))
    stale = json.loads((out / "checkpoint.json").read_text())
    stale["documents_done"] = 1500
    stale["train"]["buffer_file"] = "buffer_train_999999.bin"          # never arrived
    (out / "checkpoint.json").write_text(json.dumps(stale))
    with pytest.raises(KeyboardInterrupt):
        resume(out, disconnect_after=2500)
    cut_newest_train_shard_short(out)
    resume(out)
    assert file_hashes(out) == file_hashes(tmp_path / "straight")


def test_resume_refuses_when_no_checkpoint_is_complete(tmp_path):
    out = interrupted_prep_with(tmp_path, "everything")
    with pytest.raises(PrepRefused, match="incomplete"):
        resume_point(out, settings())


def test_a_damaged_checkpoint_file_with_nothing_older_is_refused_not_restarted(tmp_path):
    # only the starting checkpoint exists, and it's damaged: say so -- don't silently start over
    with pytest.raises(KeyboardInterrupt):
        prep(tmp_path / "out", Stream(PAGES, disconnect_after=50))
    (tmp_path / "out" / "checkpoint.json").write_text("{")
    with pytest.raises(PrepRefused, match="incomplete"):
        resume_point(tmp_path / "out", settings())


def test_resume_refuses_different_settings(tmp_path):
    with pytest.raises(KeyboardInterrupt):
        prep(tmp_path / "out", Stream(PAGES, disconnect_after=700))
    with pytest.raises(PrepRefused, match="different settings"):
        resume_point(tmp_path / "out", settings(shard_size=3000))


def test_a_fresh_prep_refuses_a_folder_holding_an_unfinished_one(tmp_path):
    with pytest.raises(KeyboardInterrupt):
        prep(tmp_path / "out", Stream(PAGES, disconnect_after=700))
    with pytest.raises(PrepRefused, match="unfinished prep"):
        prep(tmp_path / "out", Stream(PAGES))


def test_text_shards_never_deletes_an_unfinished_whole_document_prep(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "story.txt").write_text("The first story. " * 10)
    with pytest.raises(KeyboardInterrupt):
        prep(tmp_path / "fineweb", Stream(PAGES, disconnect_after=700))
    before = file_hashes(tmp_path / "fineweb")
    with pytest.raises(PrepRefused, match="whole documents"):
        text_shards(tmp_path / "docs", TOKENIZER, tmp_path / "fineweb", 0.9)
    assert file_hashes(tmp_path / "fineweb") == before


# ---------- prepare_data.py: resumes when run again, checks a finished prep, refuses what it can't do ----------

spec = importlib.util.spec_from_file_location("prepare_data", SRC / "run" / "prepare_data.py")
prepare_data = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare_data)


class FakeFineWeb(Stream):
    # FineWeb, without the download: the same pages, as rows, failing partway if asked to
    def __init__(self, fail_at_page=None, error=ConnectionError):
        super().__init__(PAGES)
        self.fail_at_page, self.error = fail_at_page, error

    def __iter__(self):
        for text in super().__iter__():
            if self.position - 1 == self.fail_at_page:
                raise self.error("simulated: the connection dropped, or a downloaded chunk was corrupt")
            yield {"text": text}


def run(monkeypatch, out, fail_at_page=None, error=ConnectionError, shard_size=1500, max_tokens=None):
    # prepare_data.py's main(), as the command line would call it -- with the fake FineWeb, pinned to a version
    monkeypatch.setattr(prepare_data, "load_dataset", lambda *args, revision, **kwargs: FakeFineWeb(fail_at_page, error))
    prepare_data.main(argparse.Namespace(out=str(out), shard_size=shard_size, max_tokens=max_tokens, train_tokens=None))


@pytest.fixture(scope="module")
def straight(tmp_path_factory):
    # one uninterrupted prep to compare against -- copy it, never change it
    out = tmp_path_factory.mktemp("straight") / "out"
    with pytest.MonkeyPatch.context() as monkeypatch:
        run(monkeypatch, out)
    return out


@pytest.mark.parametrize("error", [ConnectionError, ValueError])     # a corrupt download chunk is a ValueError
def test_prepare_data_resumes_when_run_again_then_checks_every_file(tmp_path, monkeypatch, capsys, straight, error):
    out = tmp_path / "out"
    with pytest.raises(error):
        run(monkeypatch, out, fail_at_page=2500, error=error)
    run(monkeypatch, out)
    assert "resuming" in capsys.readouterr().out
    assert data_files(out) == data_files(straight)
    # once more: every file checked, then the kept checkpoints -- and any temporary file a kill left -- go
    (out / "buffer_val_000003.bin.tmp").write_bytes(b"half")
    run(monkeypatch, out)
    assert "every file is there in full" in capsys.readouterr().out
    assert file_hashes(out) == data_files(straight)


@pytest.mark.parametrize("lost", ["the last train shard", "the val shard", "info.json and the last train shard"])
def test_prepare_data_redoes_the_end_when_a_finished_prep_is_missing_a_file(tmp_path, monkeypatch, capsys, straight, lost):
    # on Google Drive, info.json can arrive before the last big shard has finished uploading
    out = tmp_path / "out"
    shutil.copytree(straight, out)
    if "train" in lost:
        max(out.glob("train_0*.bin")).unlink()
    if "val" in lost:
        max(out.glob("val_0*.bin")).unlink()
    if "info.json" in lost:
        (out / "info.json").unlink()
    run(monkeypatch, out)
    if "info.json" not in lost:
        assert "a file is missing or short" in capsys.readouterr().out
    assert data_files(out) == data_files(straight)


def test_prepare_data_refuses_a_checked_prep_that_later_lost_a_file(tmp_path, monkeypatch, capsys, straight):
    # once checked, a prep's checkpoints are gone -- a file deleted after that can't be redone
    out = tmp_path / "out"
    shutil.copytree(straight, out)
    run(monkeypatch, out)
    assert "every file is there in full" in capsys.readouterr().out
    max(out.glob("train_0*.bin")).unlink()
    with pytest.raises(PrepRefused, match="no checkpoint to redo them from"):
        run(monkeypatch, out)


def test_prepare_data_refuses_an_unfinished_prep_started_with_other_settings(tmp_path, monkeypatch, capsys):
    with pytest.raises(ConnectionError):
        run(monkeypatch, tmp_path / "out", fail_at_page=2500)
    with pytest.raises(PrepRefused, match="run it with the same options"):
        run(monkeypatch, tmp_path / "out", max_tokens=20_000.0)
    assert "resuming" not in capsys.readouterr().out                 # refused before saying it's resuming


def test_prepare_data_refuses_a_finished_prep_made_with_other_settings(tmp_path, monkeypatch):
    # e.g. a quick 10M-token check made in the folder the full prep is about to use
    run(monkeypatch, tmp_path / "out", max_tokens=20_000.0)
    with pytest.raises(PrepRefused, match="finished prep made with different settings"):
        run(monkeypatch, tmp_path / "out")


@pytest.mark.parametrize("bad", [dict(shard_size=0), dict(max_tokens=0.5), dict(max_tokens=math.nan),
                                 dict(max_tokens=math.inf)])
def test_prepare_data_refuses_bad_options_before_downloading_anything(tmp_path, monkeypatch, bad):
    def no_download(*args, **kwargs):
        raise AssertionError("FineWeb was opened before the options were checked")
    monkeypatch.setattr(prepare_data, "load_dataset", no_download)
    options = {"out": str(tmp_path / "out"), "shard_size": 1500, "max_tokens": None, "train_tokens": None} | bad
    with pytest.raises(PrepRefused, match="must be"):
        prepare_data.main(argparse.Namespace(**options))


def test_without_train_tokens_the_settings_and_checkpoints_are_as_ever(tmp_path, monkeypatch, straight):
    info = json.loads((straight / "info.json").read_text())
    assert info == {"source": "HuggingFaceFW/fineweb-edu sample-10BT @ 87f09149ef4734204d70ed1d046ddc9ca3f2b8f9",
                    "train_fraction": 0.99, "whole_documents": True, "shard_size": 1500, "val_shard_size": 10_000_000,
                    "max_tokens": None, "train_tokens": info["train_tokens"], "val_tokens": info["val_tokens"],
                    "train_shards": info["train_shards"], "val_shards": info["val_shards"]}
    with pytest.raises(ConnectionError):
        run(monkeypatch, tmp_path / "out", fail_at_page=2500)
    assert json.loads((tmp_path / "out" / "checkpoint.json").read_text())["stream"] == {"position": 2000}


def test_prepare_data_says_what_to_do_after_each_kind_of_stop():
    assert prepare_data.stop_message(PrepRefused("different settings")).startswith("prep refused")
    assert "out of disk space" in prepare_data.stop_message(OSError(errno.ENOSPC, "No space left on device"))
    for interruption in (ConnectionError("dropped"), ValueError("corrupt chunk"), KeyboardInterrupt()):
        assert "run the same command again" in prepare_data.stop_message(interruption)


# what only `python prepare_data.py` itself does: the exit code, and the message (traceback or not)
FAKE_COMMAND = """
import os, runpy, sys
import datasets

class FakeFineWeb:
    position = 0
    def __iter__(self):
        while self.position < 3500:
            if self.position == int(os.environ["FAIL_AT_PAGE"]):
                raise ValueError("simulated: a downloaded chunk was corrupt")
            self.position += 1
            yield {"text": f"Web page {self.position - 1} says the Martians landed near town number {(self.position - 1) * 7}."}
    def state_dict(self):
        return {"position": self.position}
    def load_state_dict(self, state):
        self.position = state["position"]

datasets.load_dataset = lambda *args, revision, **kwargs: FakeFineWeb()
sys.argv = sys.argv[1:]                     # as if run as: python prepare_data.py --out ...
runpy.run_path(sys.argv[0], run_name="__main__")
"""


def test_the_command_exits_with_the_right_code_and_message(tmp_path):
    script = tmp_path / "fake_command.py"
    script.write_text(FAKE_COMMAND)

    def command(fail_at_page, *options):
        env = dict(os.environ, PYTHONPATH=str(SRC), HF_HUB_OFFLINE="1", FAIL_AT_PAGE=str(fail_at_page))
        return subprocess.run([sys.executable, str(script), str(SRC / "run" / "prepare_data.py"), "--shard-size", "1500",
                               "--out", str(tmp_path / "out"), *options], capture_output=True, text=True, env=env,
                              timeout=120)

    stopped = command(2500)
    assert stopped.returncode == 1
    assert "Traceback" in stopped.stderr and "run the same command again" in stopped.stderr
    refused = command(-1, "--max-tokens", "2e4")                   # an unfinished prep, with other settings
    assert refused.returncode == 1
    assert "prep refused" in refused.stderr and "Traceback" not in refused.stderr
    assert "run the same command again" not in refused.stderr
    resumed = command(-1)
    assert resumed.returncode == 0 and "resuming" in resumed.stdout


@pytest.mark.parametrize("output", ["open", "closed"])       # closed: e.g. piped into `head`, which has quit
def test_quit_now_doesnt_wait_for_background_threads_or_leave_a_warning(tmp_path, output):
    # like the FineWeb downloader: a thread that never finishes, and a semaphore a normal exit would clean
    # up. (A "spawn" lock, so the warning would show on Linux too -- there, by default, no warning is possible.)
    script = tmp_path / "hang.py"
    close_output = 'print("unflushed", end=""); os.close(1)' if output == "closed" else ""
    script.write_text(f"""
import multiprocessing, os, runpy, threading, time
quit_now = runpy.run_path({str(SRC / "run" / "prepare_data.py")!r})["quit_now"]
threading.Thread(target=time.sleep, args=(3600,)).start()
lock = multiprocessing.get_context("spawn").Lock()
{close_output}
quit_now(3)
""")
    env = dict(os.environ, PYTHONPATH=str(SRC), HF_HUB_OFFLINE="1")
    result = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, env=env, timeout=60)
    assert result.returncode == 3
    assert "leaked semaphore" not in result.stderr


# ---------- --train-tokens: all of sample-10BT, then the pages sample-100BT has and it doesn't ----------
# Real streaming datasets over small parquet files, so the stream's own save and restore are what's tested.

OLD_ROWS = [(f"old-{i}", text) for i, text in enumerate(PAGES)]                              # sample-10BT
NEW_ROWS = [(f"new-{j}", f"New page {j} says the Venusians landed near city {j * 3}.") for j in range(4000)]
# sample-100BT holds all of sample-10BT's pages (its val ones too), among others, in its own order
ROWS_100BT = [row for pair in zip(NEW_ROWS, OLD_ROWS) for row in pair] + NEW_ROWS[len(OLD_ROWS):]


def write_parquet(folder, name, rows, files):
    size = math.ceil(len(rows) / files)
    for number in range(files):
        chunk = rows[number * size : (number + 1) * size]
        pq.write_table(pa.table({"id": [i for i, _ in chunk], "text": [t for _, t in chunk]}),
                       folder / f"{name}_{number}.parquet", row_group_size=400)
    return sorted(str(path) for path in folder.glob(f"{name}_*.parquet"))


@pytest.fixture(scope="module")
def parquet_files(tmp_path_factory):
    folder = tmp_path_factory.mktemp("parquet")
    return {"sample-10BT": write_parquet(folder, "ten", OLD_ROWS, 4),
            "sample-100BT": write_parquet(folder, "hundred", ROWS_100BT, 5)}


class DropsAfter:
    # a stream that raises after this many rows, as a dropped connection would -- and otherwise is the stream
    def __init__(self, rows, count):
        self.rows, self.count = rows, count
        self.state_dict, self.load_state_dict = rows.state_dict, rows.load_state_dict

    def __iter__(self):
        for number, row in enumerate(self.rows):
            if number == self.count:
                raise ConnectionError("simulated: the connection dropped")
            yield row


def run_parquet(monkeypatch, parquet_files, out, train_tokens=None, drop_after=None, id_fetches=None):
    # prepare_data.py's main() on the parquet files; drop_after, e.g. {"sample-100BT": 3000}: that stream drops
    # after that many rows ("sample-10BT ids": the read of its id column). id_fetches (a list) collects the columns
    # asked of each stream.
    def load(path, name, split, streaming, revision, columns=None):
        rows = datasets.load_dataset("parquet", data_files=parquet_files[name], split=split, streaming=streaming,
                                     columns=columns)
        if id_fetches is not None:
            id_fetches.append((name, columns))
        stream = name if columns is None else f"{name} ids"
        return DropsAfter(rows, drop_after[stream]) if drop_after and stream in drop_after else rows
    monkeypatch.setattr(prepare_data, "load_dataset", load)
    prepare_data.main(argparse.Namespace(out=str(out), shard_size=1500, max_tokens=None, train_tokens=train_tokens))


def tokens_of(out, name):
    return np.concatenate([np.fromfile(path, dtype=np.uint16) for path in shard_paths(out, name)])


def encoded(texts):
    # what a prep writes for these pages: each page's tokens, then <|endoftext|>
    return np.concatenate([TOKENIZER(text)["input_ids"] + [TOKENIZER.eos_token_id] for text in texts])


@pytest.fixture(scope="module")
def whole_10bt(parquet_files, tmp_path_factory):
    # a prep of sample-10BT alone (no --train-tokens): what the others must start with
    out, fetches = tmp_path_factory.mktemp("whole_10bt") / "out", []
    with pytest.MonkeyPatch.context() as monkeypatch:
        run_parquet(monkeypatch, parquet_files, out, id_fetches=fetches)
    assert fetches == [("sample-10BT", None)]          # never sample-100BT, never the ids
    return out


@pytest.fixture
def measured_10bt(monkeypatch, whole_10bt):
    # the two sizes prepare_data.py knows for the real sample-10BT, here those of the small stand-in
    info = json.loads((whole_10bt / "info.json").read_text())
    monkeypatch.setattr(prepare_data, "TRAIN_TOKENS_10BT", info["train_tokens"])
    monkeypatch.setattr(prepare_data, "VAL_TOKENS_10BT", info["val_tokens"])
    monkeypatch.setattr(prepare_data, "PAGES_10BT", len(OLD_ROWS))
    return info["train_tokens"]


def test_train_tokens_adds_the_new_pages_of_100bt_to_train_only(tmp_path, monkeypatch, capsys, parquet_files,
                                                                whole_10bt, measured_10bt):
    wanted, fetches = measured_10bt + 30_000, []
    run_parquet(monkeypatch, parquet_files, tmp_path / "out", train_tokens=wanted, id_fetches=fetches)
    out = capsys.readouterr().out
    assert "WARNING" not in out and "reading the page ids of sample-10BT" in out
    assert ("sample-10BT", ["id"]) in fetches                       # only the id column is asked for
    info = json.loads((tmp_path / "out" / "info.json").read_text())
    assert info["train_tokens"] == wanted
    assert info["val_tokens"] == json.loads((whole_10bt / "info.json").read_text())["val_tokens"]
    assert info["source"].startswith("HuggingFaceFW/fineweb-edu sample-10BT, then sample-100BT's other pages @ ")
    # val is sample-10BT's, untouched; train is sample-10BT's train, then new pages only (none of the 10BT
    # ones that sample-100BT repeats), in sample-100BT's order, the last one cut off where the count is reached
    assert tokens_of(tmp_path / "out", "val").tolist() == tokens_of(whole_10bt, "val").tolist()
    train = tokens_of(tmp_path / "out", "train")
    assert train[:measured_10bt].tolist() == tokens_of(whole_10bt, "train").tolist()
    assert train[measured_10bt:].tolist() == encoded(text for _, text in NEW_ROWS)[:30_000].tolist()
    ids_file = tmp_path / "out" / "sample-10BT-ids.txt"           # kept for a resume; no shard, no leftover .tmp
    assert ids_file.read_text().split("\n") == [i for i, _ in OLD_ROWS] + [""]
    assert not list((tmp_path / "out").glob("*.tmp"))


def test_the_skipped_pages_are_counted_and_printed(tmp_path, monkeypatch, capsys, parquet_files, measured_10bt):
    run_parquet(monkeypatch, parquet_files, tmp_path / "out", train_tokens=measured_10bt + 30_000)
    out = capsys.readouterr().out
    counts = re.search(r"sample-100BT: ([\d,]+) pages read, ([\d,]+) skipped", out).groups()
    read, skipped = (int(n.replace(",", "")) for n in counts)
    assert 0 < read <= len(ROWS_100BT)
    assert skipped == sum(i.startswith("old-") for i, _ in ROWS_100BT[:read]) > 0       # sample-10BT's pages
    assert f"({skipped / read:.2%}) -- already in sample-10BT\n" in out
    assert "since this run started" not in out


def test_a_bigger_train_tokens_starts_with_exactly_a_smaller_ones_train_tokens(tmp_path, monkeypatch, parquet_files,
                                                                              measured_10bt):
    # large's prep and XL's: same stream, same order
    run_parquet(monkeypatch, parquet_files, tmp_path / "small", train_tokens=measured_10bt + 20_000)
    run_parquet(monkeypatch, parquet_files, tmp_path / "big", train_tokens=measured_10bt + 45_000)
    small, big = tokens_of(tmp_path / "small", "train"), tokens_of(tmp_path / "big", "train")
    assert len(small) == measured_10bt + 20_000 and len(big) == measured_10bt + 45_000
    assert big[:len(small)].tolist() == small.tolist()


def test_a_prep_that_runs_out_of_100bt_pages_says_so(tmp_path, monkeypatch, capsys, parquet_files, measured_10bt):
    run_parquet(monkeypatch, parquet_files, tmp_path / "out", train_tokens=measured_10bt + 10_000_000)
    assert "WARNING: wanted" in capsys.readouterr().out


@pytest.mark.parametrize("drop_after", [
    {"sample-10BT": 2500},          # inside sample-10BT
    {"sample-10BT": 3499},          # its last page
    {"sample-100BT": 0},            # the first page of sample-100BT (the batch spanning both is redone)
    {"sample-100BT": 3000},         # inside sample-100BT
    {"sample-100BT": 5000},         # later, after a checkpoint that has sample-10BT's stream at its end
])
def test_an_interrupted_train_tokens_prep_resumes_to_exactly_the_same_files(tmp_path, monkeypatch, capsys,
                                                                           parquet_files, measured_10bt, drop_after):
    wanted = measured_10bt + 40_000
    run_parquet(monkeypatch, parquet_files, tmp_path / "straight", train_tokens=wanted)
    first, second = [], []
    with pytest.raises(ConnectionError):
        run_parquet(monkeypatch, parquet_files, tmp_path / "out", train_tokens=wanted, drop_after=drop_after,
                    id_fetches=first)
    stopped_in_10bt = "sample-10BT" in drop_after       # then the ids weren't read yet
    assert first.count(("sample-10BT", ["id"])) == (0 if stopped_in_10bt else 1)
    capsys.readouterr()
    run_parquet(monkeypatch, parquet_files, tmp_path / "out", train_tokens=wanted, id_fetches=second)
    assert second.count(("sample-10BT", ["id"])) == (1 if stopped_in_10bt else 0)     # else: read from the file
    assert "(counted since this run started)" in capsys.readouterr().out
    assert data_files(tmp_path / "out") == data_files(tmp_path / "straight")
    stream = json.loads((tmp_path / "out" / "checkpoint.json").read_text())["stream"]
    assert stream.keys() == {"sample-10BT", "sample-100BT"}


def test_a_cut_short_ids_file_is_refused(tmp_path, monkeypatch, parquet_files, measured_10bt):
    out = tmp_path / "out"
    with pytest.raises(ConnectionError):
        run_parquet(monkeypatch, parquet_files, out, train_tokens=measured_10bt + 40_000,
                    drop_after={"sample-100BT": 3000})
    ids_file = out / "sample-10BT-ids.txt"
    ids_file.write_text("".join(f"{i}\n" for i, _ in OLD_ROWS[:-5]))           # as if the upload stopped early
    with pytest.raises(PrepRefused, match=r"has 3,495 ids, not 3,500.* delete that file and run the same command"):
        run_parquet(monkeypatch, parquet_files, out, train_tokens=measured_10bt + 40_000)
    ids_file.write_text("".join(f"{i}\n" for i, _ in OLD_ROWS)[:-1])            # stopped inside the last line
    with pytest.raises(PrepRefused, match=r"has 3,499 ids, not 3,500.* delete that file"):
        run_parquet(monkeypatch, parquet_files, out, train_tokens=measured_10bt + 40_000)


def test_an_ids_list_stopped_partway_is_never_used(tmp_path, monkeypatch, parquet_files, measured_10bt):
    # written whole or not at all: a drop while listing the ids leaves no sample-10BT-ids.txt, so the next run
    # lists them again and ends exactly as an uninterrupted prep
    wanted, out = measured_10bt + 40_000, tmp_path / "out"
    run_parquet(monkeypatch, parquet_files, tmp_path / "straight", train_tokens=wanted)
    with pytest.raises(ConnectionError):
        run_parquet(monkeypatch, parquet_files, out, train_tokens=wanted, drop_after={"sample-10BT ids": 2000})
    assert not (out / "sample-10BT-ids.txt").exists()
    run_parquet(monkeypatch, parquet_files, out, train_tokens=wanted)
    assert data_files(out) == data_files(tmp_path / "straight")


def test_a_stream_restored_from_its_end_has_nothing_more(parquet_files):
    # what a resume inside sample-100BT relies on for sample-10BT
    rows = datasets.load_dataset("parquet", data_files=parquet_files["sample-10BT"], split="train", streaming=True)
    assert len(list(rows)) == len(OLD_ROWS)
    again = datasets.load_dataset("parquet", data_files=parquet_files["sample-10BT"], split="train", streaming=True)
    again.load_state_dict(rows.state_dict())
    assert list(again) == []


@pytest.mark.parametrize("bad, match", [
    (dict(train_tokens=math.nan), "must be a number above"), (dict(train_tokens=math.inf), "must be a number above"),
    (dict(train_tokens=1e9), "must be a number above"),
    (dict(train_tokens=9_854_302_149.0), "must be a number above"),         # sample-10BT's own size: nothing to add
    (dict(train_tokens=2e10, max_tokens=1e10), "can't be used together"),
])
def test_train_tokens_refuses_what_it_cant_do_before_opening_a_dataset(tmp_path, monkeypatch, bad, match):
    def no_download(*args, **kwargs):
        raise AssertionError("FineWeb was opened before the options were checked")
    monkeypatch.setattr(prepare_data, "load_dataset", no_download)
    options = {"out": str(tmp_path / "out"), "shard_size": 1500, "max_tokens": None, "train_tokens": None} | bad
    with pytest.raises(PrepRefused, match=match):
        prepare_data.main(argparse.Namespace(**options))
