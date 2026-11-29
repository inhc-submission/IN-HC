# IN-HC codec

IN-HC is a HybridCodec model in the SED_AED configuration:

- **Encoder and decoder:** a DAC-style convolutional encoder (strides 4, 5, 6, 8) maps 24 kHz audio to a
  25 Hz latent; the decoder mirrors it.
- **Quantizers:**
  - a semantic quantizer (1 × 16,384), whose output is regressed onto layer 17 of a data2vec-AQC Large
    teacher during training;
  - an acoustic residual quantizer (11 × 1,024) on what the semantic stream leaves.
- **Adapters:** ConvNeXt adapters (5 blocks each) before and after both quantizers.
- **Size:** 159.6M parameters, non-causal.

The code descends from [DualCodec](https://github.com/jiaqili3/DualCodec) (MIT; see `LICENSE`). See the
top-level README for installation, the released checkpoint and the full recipes.

## Inference

```python
from hybridcodec.inhc import INHC
codec = INHC.from_pretrained("../checkpoints/IN-HC", device="cuda")
codes = codec.encode(wav, sr, n_codebooks=8)    # [B, 8, T'], semantic codebook first
audio = codec.decode(codes)                     # [B, 1, T] at 24 kHz
```

On CUDA it runs under fp16 autocast; pass `autocast=False` for fp32.

| Script | Purpose |
|---|---|
| `extract_codes.py` | encode a `wav.scp` to codes on disk (`.pt` per utterance), or decode codes back to audio |
| `infer_audios.py` | encode + decode a `wav.scp` at several numbers of codebooks (the decode stage of the evaluation) |
| `evaluate.py` | any of decode, WER, SIM, UTMOS and benchmark (RTF) for one checkpoint and one test set |
| `run_eval.sh` | `evaluate.py` over the released test sets (see `../eval/README.md` to build them) |
| `benchmark_rtf.py` | parameter count and real-time factor |

## Training

| File | Purpose |
|---|---|
| `run_train.sh <arm>` | launches `train.py` with `accelerate`; arms are defined in `arms.sh` |
| `hybridcodec/conf/inhc_train.yaml` | training from scratch (arm `train`) |
| `hybridcodec/conf/inhc_finetune.yaml` | fine-tuning the released checkpoint (arm `finetune`) |
| `hybridcodec/conf/data/segments.yaml` | the data loader (`SegmentDataset`; Kaldi dirs with `segments` or `utt2dur`) |
| `hybridcodec/conf/machine/default.yaml` | paths: teacher (`D2VAQC_PATH`) and output directory (`LOG_DIR`) |
| `build_segment_index.py` | builds the segment index once, before a multi-GPU launch |
| `stage_local_audio.py` | optional: copies long recordings to node-local disk (`LOCAL_AUDIO_MIRROR`) |
| `convert_data2vec_aqc_to_hf.py` | converts a fairseq data2vec-AQC checkpoint to Hugging Face format (the teacher) |

Settings are passed through environment variables (`DATA_DIR`, `D2VAQC_PATH`, `LOG_DIR`, `EXP_NAME`,
`INHC_CKPT`, `BATCH_SIZE`, `MAX_STEPS`), and any hydra override can be appended:

```bash
DATA_DIR=<kaldi dir> D2VAQC_PATH=<teacher> BATCH_SIZE=16 GPUS=0,1,2 bash run_train.sh train
bash run_train.sh train trainer.args.resume=true        # resume from the newest checkpoint
```

Training code paths:

- `hybridcodec/model_codec/trainer.py`: the generator and discriminator steps and all losses;
- `hybridcodec/model_codec/hybridcodec_model.py`, `dac_model.py`, `dac_quantize.py`: the model;
- `hybridcodec/semantic/teachers.py`: the teacher (features are not normalised);
- `hybridcodec/dataset/`: data loading and samplers;
- `hybridcodec/utils/base_trainer.py`: the loop, learning-rate schedule, checkpointing and resuming.

Each training checkpoint directory holds `model.safetensors` (generator, loadable with
`INHC.from_pretrained` once `config.yaml` is copied next to it), `model_1.safetensors` (discriminator),
and the optimizer and random states.

## Evaluation

```bash
python evaluate.py --stages decode,wer,sim,utmos \
    --config hybridcodec_25hz_16384_1024_12vq_SED_AED.yaml --ckpt ../checkpoints/IN-HC/model.safetensors \
    --wav-scp ../eval/test_sets/hindi/wav.scp --ref ../eval/test_sets/hindi/text \
    --gt-dir ../eval/test_sets/hindi/wav --out-dir inference_audios/released/hindi \
    --lang hi --asr-backend indicconformer \
    --indicconformer-path ../asr_models/indic-conformer-600m-multilingual   # English: --lang en --asr-backend whisper
```

- **WER:** IndicConformer-600M (CTC) for Indian languages and faster-whisper large-v3 (beam 5) for
  English. Text is lower-cased, ASCII punctuation is removed and whitespace collapsed; WER is pooled over
  the test set.
- **SIM:** RawNet3 (ESPnet-SPK) cosine similarity between each decoded utterance and its original.
- **UTMOS:** UTMOS22 strong (SpeechMOS).

Install the scoring dependencies with `pip install -e ".[eval]"`, then keep only the GPU build of
ONNX Runtime (faster-whisper pulls in the CPU build, which hides it):
`pip uninstall -y onnxruntime onnxruntime-gpu && pip install --no-deps onnxruntime-gpu==1.20.2`.
