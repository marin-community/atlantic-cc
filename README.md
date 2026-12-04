![Atlantic-CC: a 17.1T token model-based processing of the Common Crawl](docs/assets/atlantic-cc-header.png)

**Atlantic-CC** is a 17.1T-token open pretraining dataset built from Common Crawl with *Generative Curation*.
Unlike prior open datasets, which rely on cheap heuristics and classifiers to decide what to keep, Generative
Curation curates with a strong LLM that follows a natural-language specification describing useful training
data. To scale this to all of Common Crawl, we distilled the LLM into a fast cascade of three classifiers and
ran it over 8.58M WARCs from 2013 to 2026. The cascade kept 61.2B documents. Global deduplication left 9.95B,
which we then decontaminated. This repo reproduces the dataset end to end.

**Paper:** [arXiv](https://arxiv.org/abs/2612.02061) ·
**Data:** [Hugging Face](https://huggingface.co/datasets/commoncrawl/atlantic-cc-v1.0) ·
**Extractor:** [resiliparse-rs fork](https://github.com/marin-community/atlantic-cc-resiliparse) ·
**Classifiers:** [fastText](https://huggingface.co/marin-community/atlantic-cc-fasttext) →
[pooled transformer](https://huggingface.co/marin-community/atlantic-cc-pooled-transformer) →
[ModernBERT](https://huggingface.co/marin-community/atlantic-cc-modernbert) ·
**Docs:** [docs/](docs/) ·
**Community:** [#atlantic-cc on Discord](https://discord.gg/fFmDdZsQzV)

## Install

```bash
git clone https://github.com/marin-community/atlantic-cc && cd atlantic-cc
uv sync --extra torch --extra extractor   # GPUs or CPU (on TPUs, --extra tpu instead of --extra torch)
```

Python 3.12. Extraction needs Linux x86_64 with glibc 2.34 or newer, where the `extractor` extra installs
production's resiliparse-rs binaries ([docs/extractor.md](docs/extractor.md)). GPUs need compute capability
7.5 or newer ([GPU requirements](docs/running.md#gpus)).

## Quickstart: one WARC

```bash
echo crawl-data/CC-MAIN-2026-12/segments/1772687277590.81/warc/CC-MAIN-20260308022436-20260308052436-00349.warc.gz > one.paths
uv run atlantic-cc extract-classify --warc-list one.paths --output out/ --backend torch --phase-a-procs 1
```

Writes `out/kept/data-4ff1f9108b5a.parquet`. The release kept 2,830 of this WARC's 19,112 pages (a GPU may
keep a few more or fewer, near a threshold).

## Reproducing the corpus

| Step | Command | Docs |
|---|---|---|
| Input list (8,582,115 WARCs) | `atlantic-cc worklist` | [worklist.md](docs/worklist.md) |
| Extract and classify | `atlantic-cc extract-classify` | [running.md](docs/running.md), [classifiers.md](docs/classifiers.md) |
| Deduplicate | `atlantic-cc dedup` | [dedup.md](docs/dedup.md) |
| Decontaminate | `atlantic-cc decon` | [decon.md](docs/decon.md) |
| Package the release | `atlantic-cc release` | [release_format.md](docs/release_format.md) |

CPU stages reproduce the release exactly. The neural classifiers match it bit for bit on production's
accelerator type and up to a few near-threshold decisions elsewhere ([reproducibility.md](docs/reproducibility.md),
[provenance.md](docs/provenance.md)).

## Tests

`uv run --extra dev pytest` runs the offline suite in a minute or two.

## Citation

```bibtex
@misc{ryan2026generative,
  title         = {Generative Curation Yields Bigger and Better Data for Pretraining LLMs},
  author        = {Ryan, Michael J. and Held, William and Kotha, Suhas and Choi, Yejin and Yang, Diyi and Liang, Percy},
  year          = {2026},
  eprint        = {2612.02061},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2612.02061}
}
```

## License

Code: Apache 2.0. Classifier weights: OpenMDW 1.1. The data is distributed by Common Crawl under its
[terms of use](https://commoncrawl.org/terms-of-use).
