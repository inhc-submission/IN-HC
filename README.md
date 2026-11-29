# IN-HC: a speech tokenizer for Indian languages

Code and model checkpoint for the paper *IN-HC: Building Speech Tokenizer for Indian Languages at Scale*
(under review).

IN-HC is a neural speech codec and tokenizer for 26 Indian languages and English, trained on 31.9k hours
of speech. It encodes 24 kHz audio into 25 Hz tokens:

- codebook 0 is semantic (16,384 entries), distilled from data2vec-AQC during training only;
- codebooks 1–11 are acoustic residual codebooks (1,024 entries each).

Any prefix of the 12 codebooks can be decoded, from 0.35 kbps (1 codebook) to 3.1 kbps (12). No
self-supervised model is needed to encode or decode.

The repository also contains IN-HC-OmniVoice, a zero-shot TTS model trained on IN-HC tokens.

| Folder | Contents | Licence |
|---|---|---|
| [`checkpoints/IN-HC/`](checkpoints/IN-HC) | the codec checkpoint (step 560k, 639 MB, Git LFS) | CC BY-NC 4.0 |
| [`codec/`](codec) | IN-HC: model, inference API, training, fine-tuning, evaluation | MIT |
| [`tts/`](tts) | IN-HC-OmniVoice: a fork of [OmniVoice](https://github.com/k2-fsa/OmniVoice) that trains and runs zero-shot TTS on IN-HC tokens | Apache-2.0 |
| [`eval/`](eval) | test lists (codec test utterances, TTS prompt–target pairs) and a script that builds the test sets | identifiers only |

## Contents

- [Models](#models)
- [Installation](#installation)
- [Inference](#inference)
- [Training the codec](#training-the-codec)
- [Fine-tuning the codec](#fine-tuning-the-codec)
- [Training IN-HC-OmniVoice](#training-in-hc-omnivoice)
- [Fine-tuning IN-HC-OmniVoice](#fine-tuning-in-hc-omnivoice)
- [Evaluation](#evaluation)
- [Licences](#licences) and [citation](#citation)

## Models

| Model | Where | Size |
|---|---|---|
| IN-HC codec | `checkpoints/IN-HC/` in this repository (Git LFS), or [`inhc-submission/IN-HC`](https://huggingface.co/inhc-submission/IN-HC) | 639 MB |
| data2vec-AQC Large teacher, converted to Hugging Face format (needed only to train or fine-tune the codec) | `inhc-submission/IN-HC`, folder `teacher/data2vec-aqc-large/` | 1.2 GB |
| IN-HC-OmniVoice (zero-shot TTS on the first 8 IN-HC codebooks) | [`inhc-submission/IN-HC-OmniVoice`](https://huggingface.co/inhc-submission/IN-HC-OmniVoice) | 2.6 GB |

The checkpoint in this repository is stored with [Git LFS](https://git-lfs.com). Clone with Git LFS
installed, or fetch it afterwards:

```bash
git lfs install
git clone https://github.com/inhc-submission/IN-HC && cd IN-HC
git lfs pull          # if checkpoints/IN-HC/model.safetensors is a small text pointer
sha256sum checkpoints/IN-HC/model.safetensors
# 4ec70adc1c255702982f3254a20bdc3a017770d888a6bb7f68733105dee515df
```

The discriminator and optimizer states are not released.

## Installation

Python ≥ 3.10 and a CUDA GPU. Install PyTorch first (pick the index URL for your CUDA version at
<https://pytorch.org/get-started/locally/>):

```bash
pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
```

With torchaudio ≥ 2.9, `torchaudio.load` also needs `pip install torchcodec`.

**Inference, TTS training and fine-tuning, evaluation** (one environment):

```bash
pip install -e codec -e tts          # codec encode/decode + IN-HC-OmniVoice
pip install -e "tts[lora]"           # + LoRA fine-tuning of IN-HC-OmniVoice
pip install -e "codec[eval]"         # + WER / SIM / UTMOS scoring
# faster-whisper installs the CPU build of onnxruntime, which hides the GPU build
# that IndicConformer needs; keep only the GPU build:
pip uninstall -y onnxruntime onnxruntime-gpu && pip install --no-deps onnxruntime-gpu==1.20.2
```

**Codec training and fine-tuning** need `transformers<5` (for the data2vec-AQC teacher), while `tts/`
needs `transformers>=5.3`, so use a second environment:

```bash
pip install -e "codec[train,eval]"
pip uninstall -y onnxruntime onnxruntime-gpu && pip install --no-deps onnxruntime-gpu==1.20.2
```

## Inference

### Encode and decode with the codec

```python
import torchaudio
from hybridcodec.inhc import INHC

codec = INHC.from_pretrained("checkpoints/IN-HC", device="cuda")   # or "inhc-submission/IN-HC"
wav, sr = torchaudio.load("speech.wav")                           # any sample rate; resampled to 24 kHz
codes = codec.encode(wav, sr, n_codebooks=8)   # LongTensor [1, 8, T'] at 25 Hz, 2.1 kbps, semantic codebook first
audio = codec.decode(codes)                    # FloatTensor [1, 1, T] at 24 kHz
torchaudio.save("resynth.wav", audio[0].cpu(), 24000)
```

- Encoding with `n` codebooks returns the first `n` codebooks of the full encoding, and `decode`
  accepts any prefix of 1–12 codebooks (`INHC.kbps(n)` gives the bitrate).
- On CUDA, encoding and decoding run under fp16 autocast; pass `autocast=False` to `from_pretrained`
  for fp32.
- `codec/extract_codes.py` writes the codes of a whole `wav.scp` to disk and decodes codes back to audio;
  `codec/infer_audios.py` resynthesises a `wav.scp` at several numbers of codebooks.

Reconstruction quality (Indic: means over 22 Indian-language test sets; English: LibriSpeech test-clean):

| Codebooks | 1 | 2 | 4 | 8 | 12 | original |
|---|---|---|---|---|---|---|
| kbps | 0.35 | 0.60 | 1.10 | 2.10 | 3.10 | – |
| Indic WER % | 45.0 | 27.4 | 23.1 | 22.3 | 22.1 | 21.9 |
| Indic SIM | 0.627 | 0.757 | 0.868 | 0.926 | 0.938 | – |
| Indic UTMOS | 3.21 | 3.23 | 3.27 | 3.22 | 3.20 | 3.12 |
| English WER % | 35.2 | 7.8 | 4.3 | 4.0 | 3.7 | 3.7 |

WER is from IndicConformer-600M (Whisper large-v3 for English), SIM is RawNet3 similarity to the
original recording, and UTMOS is UTMOS22.

### Zero-shot TTS with IN-HC-OmniVoice

```python
import soundfile as sf
from omnivoice import OmniVoice

model = OmniVoice.from_pretrained("inhc-submission/IN-HC-OmniVoice", device_map="cuda")
audio = model.generate(
    text="इसके अलावा कई सारी ऐसे पत्रिकाएँ भी समाचार पत्र के साथ आती हैं", language="hi",
    ref_audio="prompt.wav", ref_text="<transcript of prompt.wav>",
    num_step=32, layer_penalty_factor=5.0,
    preprocess_prompt=False, postprocess_output=False, denoise=False,
)[0]                                            # numpy array, 24 kHz
sf.write("out.wav", audio, 24000)
```

These are the recommended settings. Language ids are those of
[`tts/omnivoice/utils/lang_map.py`](tts/omnivoice/utils/lang_map.py) (e.g. `hi`, `ta`, `brx`, `en`). The
model's `hybridcodec.json` names the IN-HC codec, which `from_pretrained` loads as the audio tokenizer.
For batch synthesis from a JSONL list, see [`tts/README_INHC.md`](tts/README_INHC.md).

## Training the codec

**Data.** Prepare a Kaldi-style data directory (several corpora can be merged into one):

| File | Format | Notes |
|---|---|---|
| `wav.scp` | `<recording-id> <path>` | WAV/FLAC of any sample rate (resampled on the fly); no piped commands |
| `segments` | `<utt-id> <recording-id> <start-s> <end-s>` | for long recordings that hold many utterances |
| `utt2dur` | `<utt-id> <seconds>` | instead of `segments`, when every file is one utterance (utt-id = recording-id) |

No transcripts are needed. Segments shorter than 1 s are dropped; each training example is a random
3.2 s crop of a segment, drawn with probability proportional to segment duration (shorter segments are
zero-padded).

**Teacher.** Download `teacher/data2vec-aqc-large/` from `inhc-submission/IN-HC`, or convert a fairseq
data2vec-AQC checkpoint with `codec/convert_data2vec_aqc_to_hf.py`.

**Launch** (in the `codec[train]` environment):

```bash
cd codec
export DATA_DIR=<data dir> D2VAQC_PATH=<teacher/data2vec-aqc-large>
python build_segment_index.py --data-dir $DATA_DIR          # once, before a multi-GPU launch
GPUS=0,1,2 bash run_train.sh train
```

This runs [`codec/hybridcodec/conf/inhc_train.yaml`](codec/hybridcodec/conf/inhc_train.yaml), the
configuration of the released checkpoint:

- batch 24 × 3.2 s per GPU (about 125 GB of GPU memory per GPU), fp32; on 40 GB GPUs set
  `BATCH_SIZE=6` and use more GPUs;
- AdamW (β = 0.8, 0.9), learning rate 1e-4, 5k warm-up steps, cosine decay towards 5e-5 over 1M steps,
  560k steps (`MAX_STEPS`);
- losses: multi-scale mel (×15), adversarial (×1) and feature matching (×2) with multi-period and
  multi-band STFT discriminators, VQ commitment and codebook losses, and distillation of the semantic
  codebook onto layer 17 of data2vec-AQC (×32);
- quantizer dropout on every example (1–11 acoustic codebooks); on 1 step in 8 the acoustic quantizer is
  bypassed and the decoder reconstructs from the semantic codebook alone, with an extra low-band mel
  loss, which trains the 0.35 kbps operating point.

Checkpoints are written every 20k steps to `codec/output_checkpoints/inhc_train/checkpoint/` (`LOG_DIR`
and `EXP_NAME` change this). Each holds the generator (`model.safetensors`), the discriminator
(`model_1.safetensors`) and the optimizer states. Resume with
`bash run_train.sh train trainer.args.resume=true`. Training logs go to wandb in offline mode by default
(`WANDB_MODE=online` to change). To use a checkpoint, copy `checkpoints/IN-HC/config.yaml` next to its
`model.safetensors` and load the directory with `INHC.from_pretrained`.

## Fine-tuning the codec

```bash
cd codec
DATA_DIR=<data dir> D2VAQC_PATH=<teacher dir> INHC_CKPT=../checkpoints/IN-HC \
BATCH_SIZE=6 MAX_STEPS=20000 GPUS=0 bash run_train.sh finetune
```

[`inhc_finetune.yaml`](codec/hybridcodec/conf/inhc_finetune.yaml) starts from the released generator with
all of IN-HC's losses, at step 0 with a lower learning rate (2e-5, 1k warm-up, cosine to 5e-6). The
released checkpoint has no discriminator, so the discriminator starts from random weights (if
`INHC_CKPT` is one of your own training checkpoints, its `model_1.safetensors` is loaded too). Batch 6
fits a 40 GB GPU. Checkpoints go to `codec/output_checkpoints/inhc_finetune/checkpoint/`.

## Training IN-HC-OmniVoice

```bash
cd tts
SRC_DATA=<Kaldi-style TTS data dir> CODEC=../checkpoints/IN-HC GPU_IDS=0,1 \
    bash examples/run_multilingual_tts_5k_hybridcodec.sh
```

`SRC_DATA` holds `wav.scp`, `text`, `utt2dur` and, ideally, `utt2lang` (`<utt-id> <language id>`). The
script

1. writes `utt2lang` from the wav paths if it is missing (`omnivoice/scripts/make_utt2lang.py`);
2. encodes every utterance with IN-HC (all 12 codebooks) into tar shards;
3. trains [`train_config_multilingual_tts_5k_hybridcodec_8cb.json`](tts/examples/config/train_config_multilingual_tts_5k_hybridcodec_8cb.json):
   OmniVoice initialised from Qwen3-0.6B, trained on the first 8 codebooks for 100k steps, learning rate
   1e-4 with 3% warm-up, weight decay 0.01, bf16, 32,768 tokens per GPU on 2 GPUs, per-codebook loss
   weights (8, 8, 6, 6, 4, 4, 2, 2). 32,768 tokens per GPU needs a large-memory GPU (the released model
   was trained on 141 GB GPUs); on 40 GB GPUs set `"batch_tokens": 8192` and
   `"gradient_accumulation_steps": 4` in a copy of the config (`TRAIN_CONFIG=<copy>`).

Set `hybridcodec` in the training config to the codec you use (`CODEC`). Checkpoints are written to
`tts/exp/omnivoice_multilingual_tts_5k_hybridcodec_8cb/checkpoint-<step>` with a `hybridcodec.json`, so
they load directly with `OmniVoice.from_pretrained(<checkpoint dir>)`. `TRAIN_CONFIG`, `OUTPUT_DIR`,
`DATA_DIR` and `TOKEN_DIR` can be overridden from the environment.

## Fine-tuning IN-HC-OmniVoice

```bash
cd tts
TRAIN_JSONL=data/my_train.jsonl DEV_JSONL=data/my_dev.jsonl bash examples/run_finetune_inhc.sh
LORA=1 TRAIN_JSONL=data/my_train.jsonl bash examples/run_finetune_inhc.sh      # LoRA adapters instead
```

Each JSONL line is `{"id": ..., "audio_path": ..., "text": ..., "language_id": ...}`. The script encodes
the audio with IN-HC and fine-tunes `inhc-submission/IN-HC-OmniVoice` (learning rate 1e-5, 5k steps; see
[`train_config_finetune_inhc.json`](tts/examples/config/train_config_finetune_inhc.json)). Details, LoRA
merging and options are in [`tts/README_INHC.md`](tts/README_INHC.md).

## Evaluation

[`eval/lists/codec/`](eval/lists/codec) lists 53,291 test utterances (Rasa and IndicVoices-R test
splits for 22 Indian languages, LibriSpeech test-clean), and [`eval/lists/tts/`](eval/lists/tts) 51,780
TTS prompt–target pairs over the same utterances.

```bash
# 1. test sets: audio (24 kHz) and transcripts for the listed utterances
pip install datasets soundfile soxr
wget https://www.openslr.org/resources/12/test-clean.tar.gz && tar xzf test-clean.tar.gz
python eval/prepare_test_sets.py --out-dir eval/test_sets --librispeech-dir LibriSpeech/test-clean

# 2. ASR models
hf download ai4bharat/indic-conformer-600m-multilingual --local-dir asr_models/indic-conformer-600m-multilingual   # gated: accept its terms
hf download Systran/faster-whisper-large-v3 --local-dir asr_models/faster-whisper-large-v3

# 3. codec: decode at 1/2/4/8/12 codebooks, then WER, SIM, UTMOS for every test set
cd codec && bash run_eval.sh && cd ..
#    a subset, or your own checkpoint:  bash run_eval.sh decode,wer,sim,utmos train "hindi test_clean"

# 4. TTS: synthesise the prompt-target pairs, then WER, SIM, UTMOS
cd tts && TEST_ROOT=../eval/test_sets ASR_MODELS=../asr_models bash examples/run_eval_indic.sh
```

WER uses IndicConformer-600M (CTC) for Indian languages and faster-whisper large-v3 for English, after
lower-casing and removing ASCII punctuation. SIM is RawNet3 cosine similarity (codec: to the original
utterance; TTS: to the prompt), and UTMOS is UTMOS22. See [`eval/README.md`](eval/README.md),
[`codec/README.md`](codec/README.md) and [`tts/README_INHC.md`](tts/README_INHC.md) for options.

## Licences

See [`THIRD_PARTY.md`](THIRD_PARTY.md). In short: our code is MIT; `codec/` derives from DualCodec (MIT);
`tts/` is a modified fork of OmniVoice (Apache-2.0, changes listed in `tts/NOTICE`); the model weights are
CC BY-NC 4.0. The test lists hold identifiers only; the audio comes from the original corpora under their
own licences.

Reconstructed and generated speech can imitate real speakers. Do not use these models to impersonate
people or to make deceptive content.

## Citation

```bibtex
@misc{inhc2026,
  title  = {{IN-HC}: Building Speech Tokenizer for Indian Languages at Scale},
  author = {Anonymous},
  year   = {2026},
  note   = {Under review}
}
```
