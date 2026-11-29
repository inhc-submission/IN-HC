# IN-HC-OmniVoice: zero-shot TTS on IN-HC tokens

This folder is a fork of [OmniVoice](https://github.com/k2-fsa/OmniVoice) (Apache-2.0, upstream commit
`08be0b4`). Upstream OmniVoice assumes that every codebook has the same size, which fits the Higgs Audio
v2 tokenizer (8 × 1,024). The fork lets each codebook have its own vocabulary, so it can train and generate
on IN-HC tokens (1 × 16,384 semantic and up to 11 × 1,024 acoustic, 25 Hz). The changes are listed in
`NOTICE`. For general OmniVoice usage (generation parameters, voice design) see the upstream repository.

## Install

```bash
pip install -e ../codec      # the IN-HC codec (audio tokenizer)
pip install -e .             # add [lora] for LoRA fine-tuning
```

## Inference

```python
from omnivoice import OmniVoice

model = OmniVoice.from_pretrained("inhc-submission/IN-HC-OmniVoice", device_map="cuda")
audio = model.generate(
    text="इसके अलावा कई सारी ऐसे पत्रिकाएँ भी समाचार पत्र के साथ आती हैं",
    language="hi",
    ref_audio="prompt.wav", ref_text="<transcript of prompt.wav>",
    num_step=32, layer_penalty_factor=5.0,
    preprocess_prompt=False, postprocess_output=False, denoise=False,
)[0]                     # numpy array at 24 kHz
```

The settings shown (32 decoding steps, layer penalty 5, no prompt pre-processing, output
post-processing or denoising) are the recommended ones. Batch synthesis from a JSONL list:
`python -m omnivoice.cli.infer_batch --model inhc-submission/IN-HC-OmniVoice --test_list <jsonl> --res_dir <dir>
--preprocess_prompt False --postprocess_output False --denoise False`.

**How the codec is found.** A checkpoint trained on IN-HC tokens carries a `hybridcodec.json`:

```json
{"codec": "inhc-submission/IN-HC"}
```

`OmniVoice.from_pretrained` then loads that codec (a Hugging Face id or a local directory such as
`../checkpoints/IN-HC`) through `omnivoice/utils/hybridcodec_tokenizer.py`, to encode the prompt and
decode the output. Training writes this file into every checkpoint (the `hybridcodec` field of the
training config). A checkpoint whose codebooks are not the Higgs layout and that has no
`hybridcodec.json` is refused instead of being decoded with the wrong codec.

Language ids are those of `omnivoice/utils/lang_map.py` (for example `hi`, `ta`, `brx`, `dgo` for
Dogri, `knn` for Konkani, `npi` for Nepali, `ory` for Odia, `en`).

## Training

```bash
SRC_DATA=<Kaldi-style TTS data dir> CODEC=inhc-submission/IN-HC GPU_IDS=0,1 \
    bash examples/run_multilingual_tts_5k_hybridcodec.sh
```

`SRC_DATA` holds `wav.scp`, `text`, `utt2dur` and, if available, `utt2lang`.

1. **Language ids:** stage 0 links `utt2lang` from `SRC_DATA`, or derives it from the wav paths with
   `omnivoice/scripts/make_utt2lang.py`.
2. **Tokens:** `omnivoice/scripts/extract_hybridcodec_tokens.py` encodes every utterance of 0.5–40 s with
   IN-HC (all 12 codebooks, fp16 autocast on GPU) into tar shards, shuffled with a fixed seed.
3. **Training:** `examples/config/train_config_multilingual_tts_5k_hybridcodec_8cb.json` trains on the
   first 8 codebooks (2.1 kbps) for 100k steps:
   - initialised from Qwen3-0.6B, with the text tokenizer extended by OmniVoice's special tokens;
   - learning rate 1e-4 with 3% warm-up and cosine decay, weight decay 0.01, bf16;
   - 32,768 tokens per GPU on 2 GPUs (sequence packing with flex attention); this needs large-memory
     GPUs (141 GB were used); on 40 GB GPUs use `"batch_tokens": 8192` with
     `"gradient_accumulation_steps": 4` in a copy of the config, passed as `TRAIN_CONFIG`;
   - per-codebook loss weights (8, 8, 6, 6, 4, 4, 2, 2);
   - the upstream recipe otherwise: 10% condition dropout, prompts of 0–30% of an utterance, language
     id given 80% of the time, no pinyin or instructions.

Checkpoints (every 5k steps) go to `exp/omnivoice_multilingual_tts_5k_hybridcodec_8cb/checkpoint-<step>`
and load with `OmniVoice.from_pretrained`. Resume with `"resume_from_checkpoint": "<checkpoint dir>"` in
the training config.

## Fine-tuning

```bash
TRAIN_JSONL=data/my_train.jsonl DEV_JSONL=data/my_dev.jsonl bash examples/run_finetune_inhc.sh
LORA=1 TRAIN_JSONL=data/my_train.jsonl bash examples/run_finetune_inhc.sh
```

Each JSONL line is `{"id": "utt1", "audio_path": "/data/utt1.wav", "text": "...", "language_id": "hi"}`
(`language_id` is optional). Stage 0 encodes the audio with IN-HC; stage 1 fine-tunes
`inhc-submission/IN-HC-OmniVoice`:

- `examples/config/train_config_finetune_inhc.json`: the full model, learning rate 1e-5, 5k steps,
  8,192 tokens per GPU, a checkpoint every 500 steps;
- `examples/config/train_config_finetune_inhc_lora.json` (`LORA=1`): LoRA adapters (rank 16) on the
  attention and MLP projections with the audio embeddings and heads fully trained, learning rate 1e-4,
  SDPA attention. Merge the adapters into a plain checkpoint with
  `omnivoice-merge-lora --base_model inhc-submission/IN-HC-OmniVoice --lora_adapter <checkpoint> --output_dir <dir>`.

The fine-tuning config must keep the checkpoint's token layout (`audio_codebook_sizes`: 1 × 16,385 and
7 × 1,025, i.e. 8 codebooks); training stops with an error otherwise. If flex attention is not available
on your GPU, add `"attn_implementation": "sdpa"` to the config.

## Evaluation

```bash
TEST_ROOT=../eval/test_sets ASR_MODELS=../asr_models bash examples/run_eval_indic.sh
```

Builds the 51,780 prompt–target pairs of `../eval/lists/tts` (stage 0, with the test sets
prepared by `../eval/prepare_test_sets.py`), synthesises them (stage 1), scores them (stage 3) with
`omnivoice/eval/indic/score_hc.py`, and tabulates (stage 4) with `omnivoice/eval/indic/score.py`:

- **WER:** IndicConformer-600M (CTC), or faster-whisper large-v3 for English;
- **SIM:** RawNet3 similarity between the generated audio and the prompt;
- **UTMOS:** UTMOS22.

`SYSTEMS` selects what is evaluated: `inhc_omnivoice` (`$INHC_OMNIVOICE`: the released model, or a
checkpoint of your own) and `gt` (the real recordings); `TEST_SETS` restricts the test sets. Scoring imports the codec's
evaluation code, so it needs `pip install -e "../codec[eval]"`.
