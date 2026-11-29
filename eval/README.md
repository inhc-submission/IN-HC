# Test lists

The test data, as identifiers. The audio and transcripts come from the public corpora and are built with
`prepare_test_sets.py`.

## Codec test sets: `lists/codec/<test_set>.tsv`

Columns `utt_id`, `corpus`. 23 test sets: 22 Indian languages (assamese, bengali, bodo, dogri, gujarati,
hindi, kannada, kashmiri, konkani, maithili, malayalam, manipuri, marathi, nepali, odia, punjabi, sanskrit,
santali, sindhi, tamil, telugu, urdu) and `test_clean` (English).

| Corpus | Utterances | Source | Utterance id |
|---|---|---|---|
| `rasa` | 41,222 | `ai4bharat/Rasa`, test split | `rasa_<language>_<filename>` |
| `indicvoices-r` | 9,449 | `ai4bharat/indicvoices_r`, test split | `<Language>_test_<speaker_id>_<row>`, `<row>` = 6-digit row index in that language's test split |
| `librispeech` | 2,620 | LibriSpeech test-clean (openslr) | standard ids |

The lists contain every test utterance of these splits (the Indian-language test sets total 50,671
utterances).

## TTS prompt–target pairs: `lists/tts/<test_set>.tsv`

Columns `target_id`, `prompt_id`, `language_id` (OmniVoice language id). 51,780 pairs: every target of
1–30 s, each with a prompt that is another utterance of the same speaker (3–10 s where available), drawn
with a fixed seed. All ids are in the codec lists.

## Rebuilding the audio

```bash
pip install datasets soundfile soxr
python eval/prepare_test_sets.py --out-dir eval/test_sets --librispeech-dir <...>/LibriSpeech/test-clean
python eval/prepare_test_sets.py --out-dir eval/test_sets --sets hindi tamil     # a subset
```

For each test set this writes `eval/test_sets/<test_set>/` with `wav.scp`, `text`, `utt2spk`, `utt2dur`
and `wav/<utt_id>.wav` (24 kHz mono 16-bit, resampled with soxr). It streams only the test splits from
Hugging Face, checks every IndicVoices-R id against its row, and fails if a listed utterance is not found.
Rasa is pinned to a fixed revision (`--rasa-revision`); `--ivr-revision` pins IndicVoices-R if a later
revision reorders its rows.

These directories are read by `codec/run_eval.sh` (`TEST_ROOT`) and `tts/examples/run_eval_indic.sh`
(`TEST_ROOT`; the pairs are read from `lists/tts`).
