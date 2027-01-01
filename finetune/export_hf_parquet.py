"""Turn the HF-style parquet shards in tts_data/<lang>/ into the folder prepare_dataset.py reads.

Each shard row holds ``<lang>`` (transcript), ``source`` (speaker01 / speaker02), ``type``
(origin_speech / vc_speech*), ``gender`` and ``audio`` ({bytes, path}). A LoRA is ONE voice,
so pick one speaker; by default only its original recordings (``origin_speech``) are kept.

    python finetune/export_hf_parquet.py --parquet-dir ../tts_data/bana --text-col bana \\
        --speaker speaker02 --out finetune/dataset_bana_spk02
    python finetune/prepare_dataset.py --dataset-dir finetune/dataset_bana_spk02 --lang bana

Writes ``<out>/metadata.csv`` (file_name|text) and ``<out>/raw_audio/*.wav`` (bytes as stored).
"""
from __future__ import annotations

import argparse
import glob
import re
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parquet-dir", required=True)
    ap.add_argument("--text-col", required=True, help="bana | hmongv")
    ap.add_argument("--speaker", required=True, help="value of the 'source' column, e.g. speaker01")
    ap.add_argument("--types", default="origin_speech",
                    help="comma list of 'type' values to keep (e.g. origin_speech,vc_speech); 'all' keeps every type")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="stop after N clips (0 = all)")
    args = ap.parse_args()

    import pyarrow.parquet as pq

    types = None if args.types == "all" else {t.strip() for t in args.types.split(",")}
    out = Path(args.out)
    (out / "raw_audio").mkdir(parents=True, exist_ok=True)
    shards = sorted(glob.glob(str(Path(args.parquet_dir) / "*.parquet")))
    if not shards:
        raise SystemExit(f"no parquet files in {args.parquet_dir}")

    n, seen = 0, set()
    with open(out / "metadata.csv", "w", encoding="utf-8") as meta:
        meta.write("file_name|text\n")
        for shard in shards:
            pf = pq.ParquetFile(shard)
            for batch in pf.iter_batches(batch_size=256, columns=[args.text_col, "source", "type", "audio"]):
                for r in batch.to_pylist():
                    if r["source"] != args.speaker or (types and r["type"] not in types):
                        continue
                    text = " ".join(str(r[args.text_col] or "").replace("|", " ").split())
                    audio = r["audio"] or {}
                    if not text or not audio.get("bytes"):
                        continue
                    name = Path(audio.get("path") or f"clip_{n:06d}.wav").name
                    name = re.sub(r"[^\w.\-]+", "_", name)
                    if name in seen:                      # same file name in two shards
                        name = f"{Path(name).stem}_{n}{Path(name).suffix}"
                    seen.add(name)
                    (out / "raw_audio" / name).write_bytes(audio["bytes"])
                    meta.write(f"{name}|{text}\n")
                    n += 1
                    if args.limit and n >= args.limit:
                        break
                if args.limit and n >= args.limit:
                    break
            if args.limit and n >= args.limit:
                break
    print(f"wrote {n} clips of {args.speaker} to {out}")


if __name__ == "__main__":
    main()
