# Bahnar and Hmong: training and inference without the Vietnamese normalizer

The Vietnamese pipeline (normalizer + sea-g2p) damages these orthographies. It rewrites
`ŏ` as `o`, splits `ơ̆` in two, and reads Hmong tone letters as English (`muôx` becomes
`mˈu ˈoˈiɜc`). Use the front-end in `src/vieneu_utils/minority/` instead, both for
training and for inference.

## Pipeline

```bash
# 1. One speaker out of the HF parquet shards (origin_speech only, by default)
python finetune/export_hf_parquet.py --parquet-dir ../tts_data/bana --text-col bana \
    --speaker speaker02 --out finetune/dataset_bana
# 2. Phonemes from the minority front-end (no Vietnamese normalizer)
python finetune/prepare_dataset.py --dataset-dir finetune/dataset_bana --lang bana --max-sec 24
# 3. Train / merge / make_voice exactly as in README.md
# 4. Inference: phonemes go straight to the engine
python finetune/infer_minority.py --lang bana --model finetune/output/bana/merged \
    --backend pytorch --voice "<name>" --text "..." --out out.wav
```

In code:

```python
from vieneu_utils.minority import phonemize
from vieneu_utils.minority.infer import synthesize, voice_embedding
wav = synthesize(tts, text, "hmongv", voice_embedding(tts, voice="<name>"))
# = tts.engine.infer(phonemes=phonemize(chunk, "hmongv"), speaker_emb=emb, ref_codes=None, use_ref_codes=False)
```

Do not call `tts.infer(text)`. It runs the Vietnamese normalizer first, and `phoneme_dict`
is applied after that damage, so it cannot fix the text.

Many clips are 15–25 s long. The default `--max-sec 15` skipped about a third of a sample.
The engine generates up to 300 frames (24 s), so `--max-sec 24` keeps them.

## Symbols

All output uses symbols that sea-g2p itself produces, so every token already has a
trained embedding. LoRA freezes `text_embeddings`. The one addition is `ʔ`, a vocabulary
token with a trained row. `ɬ`, `ç` and onset `c` are also in the vocabulary, but their
rows were never trained (they still equal the shared init vector), so they are not used.
`tests/test_minority_frontend.py` checks the inventory.

Format, as in sea-g2p: `onset + medial w + ˈ + nucleus + tone + coda`, with syllables
separated by spaces.

## Bahnar (`bahnar.py`)

- **Tone:** none. Every syllable uses the ngang (level) tone, which sea-g2p writes without
  a digit.
- **Stress:** the last syllable of a word gets `ˈ` and presyllables get `ˌ`, so `tơdrong`
  becomes `t̪ˌəː dɹˈɔːŋ`.
- **Vowel length:** plain vowels are long and breve vowels are short. This extends
  sea-g2p's `a/ă = aː/a` convention, so `rong` becomes `ɹˈɔːŋ` and `rŏng` becomes `ɹˈɔŋ`.
- **Consonants:**
  - `ƀ` and `'b` become `b`.
  - `đ` becomes `ɗ`.
  - `č` and `ch` become `tʃ` as an onset and `c` as a coda.
  - `ñ` and `nh` become `ɲ`.
  - `j` becomes `dʒ`.
  - Before a sonorant, `'` becomes `ʔ`.
  - `K’Nớ` / `M’Đrắk` get a schwa presyllable (`kə.nớ`).
- **Numbers (news register, from the bana-vi corpus):**

  | Value | Words |
  |---|---|
  | 1–9 | minh, 'băl, pêng, puăn, pơđăm, tơdrâu, tơpơh, tơhngam, tơxĭnh |
  | 10 | minh jĭt |
  | tens | N jĭt |
  | 100 | hriêng |
  | 1000 | rơbâu |
  | 10⁶ | triu |
  | 10⁹ | ti |
  | 0 | không |
  | "lẻ" | le |
  | decimal point | phei |
  | % | phân trăm |

## Hmong, Vietnamese script (`hmong.py`)

- **Tones:** the eight tones are mapped to sea-g2p's tone symbols by pitch shape:

  | Tone letter | ∅ | z | x | r | k | s | v | l |
  |---|---|---|---|---|---|---|---|---|
  | Symbol | (none) | 1 | 5 | ɜ | 4 | 2 | 6 | 64 |

  The letters were paired with RPA tones through corpus cognates: `nhoz`=nyob, `ntux`=ntuj,
  `ntơưr`=ntawv, `hêik`=hais, `txos`=txog, `cơưv`=kawm.
- **Contrasts Vietnamese lacks** are kept as sequences of trained symbols:
  - aspiration: `ph`, `th`→`t`, `kh`, `cx`→`tsh`
  - prenasalised stops: `b`→`mb`, `g`→`ŋk`, `nt`, `nx`, `nz`, `nj`, `nr`
  - retroflexes: `ts`→`tʃ`, `tr`→`tɹ`, `s`→`ʃ`
  - back stops: `c`/`k`/`q`/`kr` become `k`/`ɡ`/`x`/`kɹ`
  - other consonants: `ch`→`kj`, `sh`→`sj`, `hl`→`hl`
- **Rhymes:** `ơư` becomes `əɪ`, `ei`/`êi` become `aːj`, `âu` becomes `əw`.
- **Numbers (from the hmongv-vi corpus):**

  | Value | Words |
  |---|---|
  | 1–9 | iz, aoz, pêz, plâuz, tsiz, trâu, shang, ziv, chuôx |
  | 10 | câuv |
  | 20 | nênhl gâuv |
  | tens | N châus/châuv (tone sandhi) |
  | 100 | puô |
  | "lẻ" | lênhx |
  | 1000 | cxênhz |
  | 10⁶ | tsaov |
  | 10⁹ | tyv |
  | % | phênhv puôk |
  | 0, decimal point | Vietnamese "không", "phẩy" |

## Both languages

- A word that carries a Vietnamese tone mark (Lò Đức Ngọc, huyện) goes through sea-g2p's
  G2P alone, one word at a time.
- All-caps acronyms (HTX, BHXH) are spelled with Vietnamese letter names.

## Open points (a native speaker should check)

- The Hmong pitch shapes for each tone letter, and the IPA values of `k`, `q`, `kr`, `d`.
  These are linguistic guesses. Every spelling contrast is preserved, so fine-tuning can
  still learn the right sounds.
- English words (Facebook, TikTok) are read with the language's own spelling rules.


# Script tuning
CUDA_VISIBLE_DEVICES=3 nohup python finetune/train_lora.py \
  --data finetune/dataset_bana_spk02/train.parquet --run bana_spk02_r64all \
  --r 64 --alpha 128 --target all --no-bf16 \
  --batch-size 4 --grad-accum 4 --lr 2e-4 --epochs 10 \
  --save-every 500 --merge \