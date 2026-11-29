# Licences

| Path | Licence | Origin |
|---|---|---|
| `LICENSE` | MIT | IN-HC authors; applies to code not listed below (`eval/`) |
| `codec/` | MIT, see `codec/LICENSE` | derived from DualCodec (Copyright (c) 2025 Jiaqi Li, Amphion); the DAC-based modules keep their original notices |
| `tts/` | Apache-2.0, see `tts/LICENSE` and `tts/NOTICE` | modified fork of OmniVoice (k2-fsa, commit `08be0b4`); the changes are listed in `tts/NOTICE` |
| `checkpoints/IN-HC/` | CC BY-NC 4.0 | IN-HC model weights (non-commercial use) |
| `eval/lists/` | identifiers only | utterance ids from the Rasa and IndicVoices-R test splits and LibriSpeech test-clean; obtain the audio from those corpora under their own licences |

The Hugging Face releases of IN-HC and IN-HC-OmniVoice are under CC BY-NC 4.0 (see their model cards);
IN-HC-OmniVoice is initialised from Qwen3-0.6B (Apache-2.0). The converted data2vec-AQC teacher keeps
the licence of the original data2vec-AQC checkpoint. The training data include corpora with their own terms and a
proprietary portion that is not redistributed.
