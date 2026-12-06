# llm-learning-dynamics-mini-repro

Small-scale reproduction of the SFT and DPO experiments from *Learning Dynamics of LLM Finetuning* (Ren & Sutherland, ICLR 2025, [arXiv:2407.10490](https://arxiv.org/abs/2407.10490)).

Pythia-70M, 320 pairs from Anthropic HH (helpful-base). 8 epochs SFT, then 8 epochs off-policy DPO. Every 10 steps the log-prob of several response types is logged on 32 training prompts.

Results: [RESULTS.md](RESULTS.md)

## Run

```
pip install -r requirements.txt
python download.py
python prepare_data.py
python run_experiment.py --pipeline base --seed 0      # also seeds 1, 2
python run_experiment.py --pipeline extend --seed 0
python make_plots.py
```

One run takes ~25 min on a GTX 1650 Ti (4 GB). Logs go to `results/<pipeline>_seed<k>.json`, plots to `results/*.png`.

`data/rephrasings.json` has the rephrased y+/y- for the 32 probe prompts (generated with Claude; the paper used ChatGPT).

SFT: AdamW, lr 1e-5, batch 4. DPO: lr 5e-6, batch 4, beta 0.1, reference = SFT model.
