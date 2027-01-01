"""Speak Bahnar / Hmong with a fine-tuned model, WITHOUT the Vietnamese normalizer.

    python finetune/infer_minority.py --lang bana --model finetune/output/bana/merged \\
        --voice "Bana nữ" --text "Kơdră jang tơbôl 25 hriêng" --out out.wav

    # print the phonemes only (no model needed)
    python finetune/infer_minority.py --lang hmongv --text "Txos nhiv no muôx 10 cxênhz" --phonemes-only

The text goes through ``vieneu_utils.minority`` and the phoneme string is passed to
``tts.engine.infer(phonemes=..., speaker_emb=...)`` — never through ``tts.infer(text)``,
whose Vietnamese normalizer would rewrite the text first.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lang", required=True, choices=["bana", "hmongv"])
    ap.add_argument("--text", help="text to speak (or --text-file)")
    ap.add_argument("--text-file")
    ap.add_argument("--model", default="pnnbao-ump/VieNeu-TTS-v3-Turbo",
                    help="merged model folder / repo (a fine-tuned model needs --backend pytorch)")
    ap.add_argument("--backend", default="auto", choices=["auto", "pytorch", "onnx"])
    ap.add_argument("--voice", help="preset voice name (from make_voice.py)")
    ap.add_argument("--ref-audio", help="clip of the speaker; its embedding is used instead of --voice")
    ap.add_argument("--out", default="out.wav")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=25)
    ap.add_argument("--phonemes-only", action="store_true", help="print the phoneme chunks and exit")
    args = ap.parse_args()

    text = args.text if args.text is not None else Path(args.text_file).read_text(encoding="utf-8") \
        if args.text_file else None
    if not text:
        raise SystemExit("give --text or --text-file")

    from vieneu_utils.minority.infer import phoneme_chunks, synthesize, voice_embedding
    if args.phonemes_only:
        for p in phoneme_chunks(text, args.lang):
            print(p)
        return

    import soundfile as sf
    from vieneu import Vieneu
    tts = Vieneu(mode="v3turbo", backbone_repo=args.model, backend=args.backend)
    emb = voice_embedding(tts, voice=args.voice, ref_audio=args.ref_audio)
    wav = synthesize(tts, text, args.lang, emb, temperature=args.temperature, top_k=args.top_k)
    sf.write(args.out, wav, tts.sample_rate)
    print(f"wrote {args.out} ({len(wav) / tts.sample_rate:.1f}s)")


if __name__ == "__main__":
    main()
