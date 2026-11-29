# IN-HC codec checkpoint (step 560k)

The released IN-HC speech codec, trained on 31.9k hours of speech in 26 Indian languages and English.
The same weights are on Hugging Face (`inhc-submission/IN-HC`, with a model card).

| File | |
|---|---|
| `model.safetensors` | generator weights, fp32, 159.6M parameters, 639 MB (stored with Git LFS) |
| `config.yaml` | model configuration (same as `codec/hybridcodec/conf/model/hybridcodec_25hz_16384_1024_12vq_SED_AED.yaml`) |

SHA-256 of `model.safetensors`: `4ec70adc1c255702982f3254a20bdc3a017770d888a6bb7f68733105dee515df`

```python
from hybridcodec.inhc import INHC
codec = INHC.from_pretrained("checkpoints/IN-HC", device="cuda")
```

The discriminator and optimizer states are not included. To fine-tune, see the top-level README.

**Licence:** these weights are licensed under CC BY-NC 4.0
(<https://creativecommons.org/licenses/by-nc/4.0/>), for non-commercial use. The code in this repository
has its own licences (see `THIRD_PARTY.md`).
