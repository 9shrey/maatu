"""Download the public test sets used in the README into data/ and build one manifest per set.

  mucs_hien     MUCS 2021 sub-task 2, Hindi-English code-switched test (OpenSLR 104, CC BY-SA 4.0).
                Real lecture speech from spoken tutorials; 30 recordings cut by the provided
                Kaldi `segments` file.
  csfleurs_hien CS-FLEURS read test, Hindi-English (byan/cs-fleurs, CC BY-NC 4.0). Real
                people reading code-switched sentences.
  csfleurs_kaen CS-FLEURS MMS test, Kannada-English (same dataset). SYNTHETIC: concatenated
                MMS-TTS speech. Reported separately and labelled as synthetic.
  fleurs_kn     FLEURS Kannada test (google/fleurs, CC BY 4.0). Real read speech, monolingual.

Manifests are JSONL: {"id", "audio", "start", "end", "text", "lang"} (start/end in seconds,
null = whole file). Usage: python scripts/fetch_data.py [set ...]
"""
from __future__ import annotations

import csv
import json
import sys
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
MAN = ROOT / "data" / "manifests"
MUCS_URL = "https://openslr.trmal.net/resources/104/Hindi-English_test.tar.gz"


def _download(url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"downloading {url}", flush=True)
    urllib.request.urlretrieve(url, tmp)
    tmp.rename(dest)
    return dest


def _safe_extract(tar: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar) as tf:
        tf.extractall(out, filter="data")  # rejects absolute paths, links outside, devices


def _write(name: str, rows: list[dict]) -> None:
    MAN.mkdir(parents=True, exist_ok=True)
    with open(MAN / f"{name}.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{name}: {len(rows)} utterances -> {MAN / (name + '.jsonl')}")


def mucs_hien() -> None:
    d = RAW / "mucs"
    tar = _download(MUCS_URL, d / "Hindi-English_test.tar.gz")
    x = d / "x"
    if not (x / "test" / "transcripts" / "segments").exists():
        _safe_extract(tar, x)
    t = x / "test" / "transcripts"
    text = dict(line.rstrip("\n").split(" ", 1) for line in open(t / "text", encoding="utf-8") if " " in line)
    rows = []
    for line in open(t / "segments"):
        utt, rec, s, e = line.split()
        if utt in text:
            rows.append({"id": utt, "audio": str((x / "test" / f"{rec}.wav").relative_to(ROOT)),
                         "start": float(s), "end": float(e), "text": text[utt], "lang": "hi"})
    _write("mucs_hien", rows)


def _hf(repo: str, patterns: list[str], local: Path) -> Path:
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo, repo_type="dataset", allow_patterns=patterns, local_dir=local))


def csfleurs(which: str) -> None:
    local = RAW / "csfleurs" / "hf"
    if which == "csfleurs_hien":
        base, pat, lang_tag = "read/test", ["read/test/metadata.jsonl", "read/test/audio/hin/*"], "hin-eng"
    else:
        base, pat, lang_tag = "mms/test", ["mms/test/metadata.jsonl", "mms/test/audio/cs_kan_eng_*/*"], "kan-eng"
    _hf("byan/cs-fleurs", pat, local)
    rows = []
    for line in open(local / base / "metadata.jsonl", encoding="utf-8"):
        r = json.loads(line)
        lang_field = r.get("language", "")
        if lang_tag not in lang_field and lang_tag.replace("-", "_") not in r.get("file_name", ""):
            continue
        path = local / base / r["file_name"]
        if not path.exists():
            continue
        rows.append({"id": r["id"], "audio": str(path.relative_to(ROOT)), "start": None, "end": None,
                     "text": r["text"], "lang": "hi" if lang_tag.startswith("hin") else "kn",
                     "synthetic": which == "csfleurs_kaen"})
    _write(which, rows)


def fleurs_kn() -> None:
    local = RAW / "fleurs"
    _hf("google/fleurs", ["data/kn_in/test.tsv", "data/kn_in/audio/test.tar.gz"], local)
    d = local / "data" / "kn_in"
    wavdir = d / "audio" / "test"
    if not wavdir.exists():
        _safe_extract(d / "audio" / "test.tar.gz", d / "audio")
    rows = []
    with open(d / "test.tsv", encoding="utf-8") as f:
        for rec in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            # id, file, raw transcription, normalised transcription, phonemes, n_samples, gender
            fid, fname, raw = rec[0], rec[1], rec[2]
            path = wavdir / fname
            if path.exists():
                rows.append({"id": f"{fid}_{Path(fname).stem}", "audio": str(path.relative_to(ROOT)),
                             "start": None, "end": None, "text": raw, "lang": "kn"})
    _write("fleurs_kn", rows)


SETS = {"mucs_hien": mucs_hien, "csfleurs_hien": lambda: csfleurs("csfleurs_hien"),
        "csfleurs_kaen": lambda: csfleurs("csfleurs_kaen"), "fleurs_kn": fleurs_kn}

if __name__ == "__main__":
    for name in sys.argv[1:] or list(SETS):
        SETS[name]()
