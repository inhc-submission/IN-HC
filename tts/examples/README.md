# Examples

| Script | What it does |
|---|---|
| [`run_multilingual_tts_5k_hybridcodec.sh`](run_multilingual_tts_5k_hybridcodec.sh) | trains IN-HC-OmniVoice from Qwen3-0.6B (IN-HC tokens, 8 codebooks) |
| [`run_finetune_inhc.sh`](run_finetune_inhc.sh) | fine-tunes IN-HC-OmniVoice on a JSONL manifest (full model, or LoRA with `LORA=1`) |
| [`run_eval_indic.sh`](run_eval_indic.sh) | zero-shot TTS evaluation on the test lists in `../eval/lists/tts` |

| Config (`config/`) | Used by |
|---|---|
| `train_config_multilingual_tts_5k_hybridcodec_8cb.json` | training from Qwen3-0.6B |
| `train_config_finetune_inhc.json`, `train_config_finetune_inhc_lora.json`, `data_config_finetune_inhc.json` | fine-tuning |

`audio_codebook_sizes` gives each codebook's vocabulary size plus one (the last id of every codebook is
its mask token): `[16385, 1025, ...]` for IN-HC. `hybridcodec` names the IN-HC codec, which every saved
checkpoint records in `hybridcodec.json`.
