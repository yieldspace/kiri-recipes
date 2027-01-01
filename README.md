# kiri-recipes

Model-specific optimization recipes, pure-PyTorch model ports, evaluation suites, and Graph IR v2 exporters for [`kiri-opt`](https://github.com/yieldspace/kiri) and [`kiri-runtime`](https://github.com/yieldspace/kiri-runtime).

## Included Recipes

| Adapter name | Directory | Description |
| --- | --- | --- |
| `chibi-asr` | `kiri_recipes/chibi/` | ChibiASR Conformer + attention decoder |
| `chibi-asr-v2` | `kiri_recipes/chibi/` | ChibiASR v2 Zipformer2 + Transducer (streaming) |
| `chibi-tts` | `kiri_recipes/chibi/` | ChibiTTS neural backbone |
| `haas` | `kiri_recipes/haas/` | HaasJaModel (FastConformer + KDA + TDT) |
| `irodori-tts` | `kiri_recipes/irodori/` | Irodori-TTS-v5-Small + Semantic-DACVAE |
| `whisper` | `kiri_recipes/whisper/` | OpenAI Whisper encoder + autoregressive decoder |

## Installation

```bash
uv pip install -e ../kiri-recipes
```

Once installed, all recipes register automatically with `kiri` via the `kiri.adapters` Python entry-point group:

```bash
kiri list recipes
kiri build irodori-tts --list-profiles
kiri build <recipe> --ckpt <path> -o <bundle_dir> --profile <name> --verify
```

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
