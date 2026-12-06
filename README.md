# Learning Dynamics of LLM Finetuning: mini reproduction (code)

This is the code for a small-scale reproduction of Ren & Sutherland, *Learning Dynamics of LLM Finetuning*, ICLR 2025 ([arXiv:2407.10490](https://arxiv.org/abs/2407.10490)). The results and their discussion are in the attached proposal PDF; this repository lets you regenerate them.

The setup is Pythia-70M trained on 320 Anthropic-HH pairs: 8 epochs of SFT, then 8 epochs of off-policy DPO. Every 10 updates, it measures log π(y | x) for 11 kinds of response on 32 training prompts.

## Requirements

- Python 3.10 or newer.
- A GPU with at least 4 GB of memory. The CPU also works, but is much slower.
- About 25 minutes per training run on a GTX 1650 Ti.

```bash
pip install -r requirements.txt     # for CUDA, install torch from https://pytorch.org first
```

## Option A: check the figures from the included logs (about 1 minute, no GPU needed)

`results/` already contains the raw probe logs of the runs reported in the PDF. Only the Pythia tokenizer is downloaded, a few MB, fetched automatically.

```bash
python make_plots.py
```

This writes the following files to `results/`:

- `fig_sft.png`
- `fig_dpo.png`
- `fig_full.png`
- `fig_extend.png`
- `verdicts.json`: the change and shape of each curve

## Option B: rerun everything from scratch

```bash
python download.py                          # Pythia-70M (~170 MB) + hh-rlhf helpful-base (~16 MB)
python prepare_data.py                      # builds data/split.json (same split: seed 0)
python run_experiment.py --pipeline base   --seed 0
python run_experiment.py --pipeline base   --seed 1
python run_experiment.py --pipeline base   --seed 2
python run_experiment.py --pipeline extend --seed 0
python make_plots.py
```

Each `run_experiment.py` call overwrites `results/<pipeline>_seed<k>.json`. Run one at a time: two runs together do not fit in 4 GB.

## What you should get

All values are changes in log π, summed over response tokens and averaged over the 32 probing prompts. The rows are for Base, seeds 0 / 1 / 2.

| quantity | expected |
|---|---|
| SFT: y⁺ | +93.3 / +96.2 / +94.0 |
| SFT: y⁻, peak then end | +10.7 → −32.8 / +10.6 → −41.3 / +10.9 → −32.7 |
| SFT: y⁺ of another training question | +80.6 / +80.7 / +81.7 |
| SFT: y⁺ of a held-out question | −67.4 / −78.3 / −71.3 |
| SFT: random tokens | −401 / −429 / −412 |
| DPO: y⁻ | −104.9 / −97.0 / −112.2 |
| DPO: y⁺ | −16.5 / −14.8 / −19.0 |
| DPO: greedy output, per token | −0.49 → −0.31 / −0.44 → −0.35 / −0.49 → −0.31 |

GPU non-determinism can move these numbers slightly. The direction of every curve should be the same.

## Files

| file | what it does |
|---|---|
| `download.py` | downloads the model and the HH data |
| `prepare_data.py` | filters single-turn pairs and makes the 320 / 32 / 32 split → `data/split.json` |
| `data/split.json` | the exact split used (included, so you can skip the download of the data if you only replot) |
| `data/rephrasings.json` | rephrasings of y⁺ and y⁻ for the 32 probing prompts, written by Claude (the paper used ChatGPT) |
| `run_experiment.py` | SFT → off-policy DPO with probing; `--pipeline extend` also trains on y⁻ during SFT |
| `make_plots.py` | figures and automatic verdicts |
| `results/*.json` | raw probe logs of the reported runs |

## Settings

| setting | value |
|---|---|
| SFT | AdamW, lr 1e-5, batch 4, 8 epochs |
| DPO | AdamW, lr 5e-6, batch 4, β = 0.1, 8 epochs, frozen reference = the SFT model |
| probing | every 10 updates; greedy decoding up to 40 tokens |
