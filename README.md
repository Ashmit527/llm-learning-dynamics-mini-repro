# Learning Dynamics of LLM Finetuning: mini reproduction

This is a small-scale reproduction of Ren & Sutherland, *Learning Dynamics of LLM Finetuning*, ICLR 2025 ([arXiv:2407.10490](https://arxiv.org/abs/2407.10490)).

The setup is Pythia-70M trained on 320 Anthropic-HH pairs: 8 epochs of SFT, then 8 epochs of off-policy DPO. Every 10 updates, it measures log π(y | x) for 11 kinds of response on 32 training prompts.

**📊 Results, graphs and discussion: [RESULTS.md](RESULTS.md).** All 6 findings of the paper are reproduced, on 3 seeds out of 3.

## Requirements

- Python 3.10 or newer.
- A GPU with at least 4 GB of memory. The CPU also works, but is much slower.
- About 25 minutes per training run on a GTX 1650 Ti.

```bash
pip install -r requirements.txt     # for CUDA, install torch from https://pytorch.org first
```

## Run

```bash
python download.py                          # Pythia-70M (~170 MB) + hh-rlhf helpful-base (~16 MB)
python prepare_data.py                      # builds data/split.json (same split: seed 0)
python run_experiment.py --pipeline base   --seed 0
python run_experiment.py --pipeline base   --seed 1
python run_experiment.py --pipeline base   --seed 2
python run_experiment.py --pipeline extend --seed 0
python make_plots.py                        # figures + results/verdicts.json
```

- Each `run_experiment.py` call writes `results/<pipeline>_seed<k>.json`.
- Run one at a time: two runs together do not fit in 4 GB.
- `make_plots.py` then draws `results/fig_sft.png`, `fig_dpo.png`, `fig_full.png` and `fig_extend.png`.
- Compare your numbers with the scorecard in [RESULTS.md](RESULTS.md). GPU non-determinism can move them slightly, but the direction of every curve should be the same.

## Files

| file | what it does |
|---|---|
| `download.py` | downloads the model and the HH data |
| `prepare_data.py` | filters single-turn pairs and makes the 320 / 32 / 32 split → `data/split.json` |
| `data/split.json` | the exact split used in the reported runs |
| `data/rephrasings.json` | rephrasings of y⁺ and y⁻ for the 32 probing prompts, written by Claude (the paper used ChatGPT) |
| `run_experiment.py` | SFT → off-policy DPO with probing; `--pipeline extend` also trains on y⁻ during SFT |
| `make_plots.py` | figures and automatic verdicts |
| `results/` | raw probe logs and figures of the reported runs |
| `RESULTS.md` | results, graphs and discussion |

## Settings

| setting | value |
|---|---|
| SFT | AdamW, lr 1e-5, batch 4, 8 epochs |
| DPO | AdamW, lr 5e-6, batch 4, β = 0.1, 8 epochs, frozen reference = the SFT model |
| probing | every 10 updates; greedy decoding up to 40 tokens |
