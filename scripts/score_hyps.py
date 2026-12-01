"""Re-score saved hypotheses (data/hyps/<set>.jsonl) without re-running STT.

For sets cut from long recordings by a segments file (MUCS), also score at the recording
level: concatenate every segment's reference, and every segment's hypothesis, in time order,
then align the two. MUCS segment times are whole seconds and drift, so a segment's audio often
holds the end of the previous sentence; recording-level WER is immune to that.

  python scripts/score_hyps.py mucs_hien
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from maatu.metrics import Score  # noqa: E402


def main() -> None:
    for name in sys.argv[1:]:
        manifest = {json.loads(line)["id"]: json.loads(line)
                    for line in open(ROOT / "data" / "manifests" / f"{name}.jsonl", encoding="utf-8")}
        hyps = [json.loads(line) for line in open(ROOT / "data" / "hyps" / f"{name}.jsonl", encoding="utf-8")]
        by_rec: dict[str, list] = defaultdict(list)
        for h in hyps:
            m = manifest[h["id"]]
            by_rec[m["audio"]].append((m["start"] or 0.0, h["ref"], h["hyp"]))
        rec_score = Score()
        for segs in by_rec.values():
            segs.sort()
            rec_score.add(" ".join(r for _, r, _ in segs), " ".join(h for _, _, h in segs), chars=False)
        path = ROOT / "results" / f"wer_{name}.json"
        out = json.loads(path.read_text()) if path.exists() else {"set": name}
        out["recording_level"] = {"recordings": len(by_rec), **rec_score.summary()}
        path.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
        print(json.dumps(out["recording_level"], ensure_ascii=False))


if __name__ == "__main__":
    main()
