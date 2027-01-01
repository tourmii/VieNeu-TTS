"""Gradio test bench for Bahnar / Hmong fine-tunes (minority-language front-end, no VI normalizer).

    CUDA_VISIBLE_DEVICES=0 python finetune/app_minority.py --lang bana --runs finetune/output --port 7861

* Language: Hmong or Bahnar. Switching loads that language's default models, sample text,
  reference clip and eval split (see ``LANGS``). ``--lang`` picks the one shown at start-up;
  ``--data`` / ``--ref`` override that language's dataset / reference clip.
* Model A / Model B: any ``<run>/merged`` folder, or any ``<run>/checkpoint-N``
  (merged on first use into ``<run>/merged-checkpoint-N``). B is optional, for A/B listening.
* "Random eval sentence" picks from the same held-out split train_lora.py used
  (seed 42, eval_ratio 0.03), fills the text and plays the real recording next to the outputs.
* Voice: speaker embedding of a reference clip (default ``finetune/mongz.wav`` for Hmong,
  ``finetune/bana.wav`` for Bahnar); drop another clip into the Reference box to change it.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "finetune"))

BASE = "pnnbao-ump/VieNeu-TTS-v3-Turbo"
HERE = Path(__file__).resolve().parent

# Per-language defaults. "audio": dataset folders whose raw_audio/ holds the eval recordings
# (the 2-speaker Bahnar set is a concatenation and has no raw_audio/ of its own).
LANGS: Dict[str, dict] = {
    "hmongv": {
        "label": "Hmong",
        "data": "finetune/dataset_hmong_spk02",
        "audio": ["finetune/dataset_hmong_spk02"],
        "ref": str(HERE / "mongz.wav"),
        "model_a": "finetune/output/hmong_spk02_r64all/checkpoint-5000",
        "model_b": "finetune/output/hmong_spk02/checkpoint-5000",
        "text": "Txos nhiv no huyện Đức Trọng muôx 10 cxênhz ha liêx têz uô kôngz nuv.",
    },
    # "bana": {
    #     "label": "Bahnar",
    #     "data": "finetune/dataset_bana_2spk",
    #     "audio": ["finetune/dataset_bana_spk01", "finetune/dataset_bana_spk02"],
    #     "ref": str(HERE / "bana.wav"),
    #     "model_a": "finetune/output/bana_2spk_r64all/merged",
    #     "model_b": "",
    #     "text": "Kơdră jang tơbôl 25 hriêng",
    # },
    "bana":{
        "label": "Bahnar",
        "data": "finetune/dataset_bana_spk02",
        "audio": ["finetune/dataset_bana_spk02"],
        "ref": str(HERE / "bana.wav"),
        "model_a": "finetune/output/bana_spk02_r64all/merged",
        "model_b": "",
        "text": "Kơdră jang tơbôl 25 hriêng",
    },
}


# ── models ───────────────────────────────────────────────────────────────────
def discover_models(runs_dir: Path) -> List[str]:
    out: List[str] = []
    for run in sorted(p for p in runs_dir.iterdir() if p.is_dir()) if runs_dir.is_dir() else []:
        if (run / "merged" / "update" / "model.safetensors").is_file():
            out.append(str(run / "merged"))
        ckpts = [c for c in run.glob("checkpoint-*") if (c / "adapter_model.safetensors").is_file()]
        for c in sorted(ckpts, key=lambda c: -int(c.name.split("-")[-1])):
            out.append(str(c))
    return out


def merge_checkpoint(ckpt: Path) -> Path:
    """Merge a LoRA checkpoint into the base once; reuse the folder afterwards."""
    out = ckpt.parent / f"merged-{ckpt.name}"
    if (out / "update" / "model.safetensors").is_file():
        return out
    import torch
    from transformers import AutoTokenizer
    from vieneu._v3_turbo_engine.hub_load_v3_turbo import load_v3_turbo_checkpoint
    from vieneu_lora.lora import export_merged, load_adapter, merge_lora_into
    tok = AutoTokenizer.from_pretrained(BASE, subfolder="update", trust_remote_code=True)
    model = load_v3_turbo_checkpoint(BASE, subfolder="update", device=torch.device("cuda"), dtype=torch.float32)
    merged = merge_lora_into(load_adapter(model, ckpt))
    export_merged(merged, tok, BASE, out, subfolder="update")
    del model, merged
    torch.cuda.empty_cache()
    return out


_TTS: Dict[str, object] = {}


def get_tts(choice: str):
    if choice not in _TTS:
        from vieneu import Vieneu
        p = Path(choice)
        repo = str(merge_checkpoint(p) if p.name.startswith("checkpoint-") else p)
        _TTS[choice] = Vieneu(mode="v3turbo", backbone_repo=repo, backend="pytorch")
    return _TTS[choice]


# ── data ─────────────────────────────────────────────────────────────────────
class EvalSet:
    def __init__(self, data_dir: Optional[Path], audio_dirs: List[Path], eval_ratio: float = 0.03, seed: int = 42):
        self.rows: List[dict] = []
        self.audio_dirs = [d / "raw_audio" for d in audio_dirs]
        pq = data_dir / "train.parquet" if data_dir else None
        if not pq or not pq.is_file():
            return
        import pyarrow.parquet as pqm
        t = pqm.read_table(str(pq), columns=["file_name", "text", "duration"]).to_pylist()
        idx = list(range(len(t)))
        np.random.default_rng(seed).shuffle(idx)          # same permutation as train_lora.py
        n_eval = max(1, int(len(t) * eval_ratio))
        self.rows = [t[i] for i in idx[:n_eval]]

    def pick(self, rng=np.random.default_rng()):
        return self.rows[int(rng.integers(len(self.rows)))] if self.rows else None

    def audio_path(self, file_name: str) -> Optional[str]:
        return next((str(d / file_name) for d in self.audio_dirs if (d / file_name).is_file()), None)


# ── synthesis ────────────────────────────────────────────────────────────────
def build_app(models: List[str], evs: Dict[str, EvalSet], refs: Dict[str, Optional[str]], start_lang: str):
    import gradio as gr
    import torch
    from vieneu_utils.minority.infer import phoneme_chunks, synthesize

    def speaker_emb(tts, ref_audio):
        if not ref_audio:
            raise gr.Error("Add a reference clip.")
        return np.asarray(tts.engine.extract_speaker_emb(ref_audio), dtype=np.float32).reshape(-1)

    def one(choice, text, lang, ref_audio, temp, top_k, seed):
        if not choice:
            return None, ""
        t0 = time.perf_counter()
        tts = get_tts(choice)
        emb = speaker_emb(tts, ref_audio)
        if seed >= 0:
            torch.manual_seed(int(seed)); np.random.seed(int(seed))
        wav = synthesize(tts, text, lang, emb, temperature=float(temp), top_k=int(top_k))
        dt = time.perf_counter() - t0
        dur = len(wav) / tts.sample_rate
        return (tts.sample_rate, wav), f"{dur:.1f}s audio in {dt:.1f}s"

    def generate(a, b, text, lang, ref_audio, temp, top_k, seed):
        if not text or not text.strip():
            raise gr.Error("Enter some text.")
        ph = "\n".join(phoneme_chunks(text, lang))
        wa, ia = one(a, text, lang, ref_audio, temp, top_k, seed)
        wb, ib = one(b, text, lang, ref_audio, temp, top_k, seed)
        return ph, wa, ia, wb, ib

    def default_models(lang):
        a, b = LANGS[lang]["model_a"], LANGS[lang]["model_b"]
        return a if a in models else models[0], b if b in models else ""

    def switch_lang(lang):
        """Language defaults; outputs of the previous language are cleared."""
        a, b = default_models(lang)
        return (a, b, LANGS[lang]["text"], refs[lang], None, "", "", None, "", None, "")

    def random_clip(lang):
        r = evs[lang].pick()
        if r is None:
            raise gr.Error(f"No eval split for {LANGS[lang]['label']}: train.parquet not found.")
        info = f"{r['file_name']}  ({r['duration']:.1f}s)"
        return r["text"], evs[lang].audio_path(r["file_name"]), info

    with gr.Blocks(title="Minority TTS test") as demo:
        gr.Markdown("## Hmong / Bahnar fine-tune test bench")
        lang = gr.Radio([(c["label"], k) for k, c in LANGS.items()], value=start_lang, label="Language")
        start_a, start_b = default_models(start_lang)
        with gr.Row():
            model_a = gr.Dropdown(models, value=start_a, label="Model A")
            model_b = gr.Dropdown([""] + models, value=start_b, label="Model B (optional, for A/B)")
        with gr.Row():
            with gr.Column(scale=3):
                text = gr.Textbox(lines=4, label="Text", value=LANGS[start_lang]["text"])
                with gr.Row():
                    rnd = gr.Button("🎲 Random eval sentence")
                    go = gr.Button("Generate", variant="primary")
                clip_info = gr.Markdown()
                gt = gr.Audio(label="Ground-truth recording (eval clip)", interactive=False)
            with gr.Column(scale=2):
                ref = gr.Audio(value=refs[start_lang], type="filepath", label="Reference voice (speaker embedding)")
                temp = gr.Slider(0.1, 1.5, value=0.8, step=0.05, label="Temperature")
                top_k = gr.Slider(1, 100, value=25, step=1, label="Top-k")
                seed = gr.Number(value=0, precision=0, label="Seed (-1 = random; same seed for A and B)")
        phon = gr.Textbox(label="Phonemes sent to the model", lines=3, interactive=False)
        with gr.Row():
            with gr.Column():
                out_a = gr.Audio(label="Model A", interactive=False)
                info_a = gr.Markdown()
            with gr.Column():
                out_b = gr.Audio(label="Model B", interactive=False)
                info_b = gr.Markdown()

        lang.change(switch_lang, inputs=[lang],
                    outputs=[model_a, model_b, text, ref, gt, clip_info, phon, out_a, info_a, out_b, info_b])
        rnd.click(random_clip, inputs=[lang], outputs=[text, gt, clip_info])
        go.click(generate, inputs=[model_a, model_b, text, lang, ref, temp, top_k, seed],
                 outputs=[phon, out_a, info_a, out_b, info_b])
    return demo


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lang", default="hmongv", choices=list(LANGS), help="language selected at start-up")
    ap.add_argument("--data", default=None,
                    help="dataset folder (train.parquet + raw_audio/) for --lang; default: see LANGS")
    ap.add_argument("--runs", default="finetune/output", help="folder holding training runs")
    ap.add_argument("--ref", default=None, help="reference clip for --lang; default: see LANGS")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=7861)
    ap.add_argument("--share", default=True, action="store_true")
    args = ap.parse_args()
    if args.data:
        LANGS[args.lang].update(data=args.data, audio=[args.data])
    if args.ref:
        LANGS[args.lang]["ref"] = args.ref
    evs = {k: EvalSet(Path(c["data"]), [Path(d) for d in c["audio"]]) for k, c in LANGS.items()}
    refs: Dict[str, Optional[str]] = {}
    for k, c in LANGS.items():
        refs[k] = c["ref"] if Path(c["ref"]).is_file() else None
        if refs[k] is None and k == args.lang:
            raise SystemExit(f"reference clip not found: {c['ref']}")
    models = discover_models(Path(args.runs))
    if not models:
        raise SystemExit(f"no merged models or checkpoints under {args.runs}")
    print("eval clips: " + ", ".join(f"{k} {len(e.rows)}" for k, e in evs.items()) + f" | models: {len(models)}")
    allowed = [str(d.resolve()) for e in evs.values() for d in e.audio_dirs]
    allowed += [str(Path(p).resolve()) for p in refs.values() if p]
    build_app(models, evs, refs, args.lang).queue(default_concurrency_limit=1).launch(
        server_name=args.host, server_port=args.port, share=args.share,
        allowed_paths=allowed)


if __name__ == "__main__":
    main()
