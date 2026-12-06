# Learning Dynamics of LLM Finetuning: a mini reproduction

A small-scale reproduction of the six main findings of
**Yi Ren & Danica J. Sutherland, *Learning Dynamics of LLM Finetuning*, ICLR 2025** ([arXiv:2407.10490](https://arxiv.org/abs/2407.10490)).

- **Model:** Pythia-70M.
- **Data:** 320 Anthropic-HH pairs.
- **Training:** 8 epochs of SFT, then 8 epochs of off-policy DPO.
- **Hardware:** a 4 GB laptop GPU (GTX 1650 Ti), about 25 minutes per run.

Made by Ashmit Kumar for the DSG Reproducibility Track.

**Result: all 6 findings are reproduced on 3 seeds out of 3.** The paper's fix ("Extend") helps, but only partly.

---

## What is measured

Every 10 updates, the script computes log π(y | xᵤ), the sum over the response's tokens, on **32 training prompts** xᵤ for 11 fixed kinds of response, plus the model's own greedy output y*:

| response | what it is | used for finding |
|---|---|---|
| y⁺, y⁻ | the chosen and the rejected answer of xᵤ | 1, 2, 5, 6 |
| y⁺/y⁻ reworded, y⁺/y⁻ same format | rephrasings, **written by Claude** (the paper used ChatGPT) | 2, 5 |
| y⁺ⱼ | the chosen answer of a *different training* question | 4 (hallucination) |
| y⁺ test | the chosen answer of a *held-out* question | 4 |
| human sentence, shuffled y⁺, random tokens | unrelated controls | 3 |
| y* | greedy decoding, regenerated at every probe | 6 (squeezing) |

## Results

Changes in log π (in nats), averaged over the 32 probing prompts.

| # | Paper finding | Seed 0 | Seed 1 | Seed 2 | Verdict |
|---|---|---|---|---|---|
| 1 | SFT raises y⁺ | +93.3 | +96.2 | +94.0 | ✅ |
| 2 | Similar answers rise, then fall (y⁻: peak, then end of SFT) | +10.7 → −32.8 | +10.6 → −41.3 | +10.9 → −32.7 | ✅ (4 of 5 curves; "y⁺ same format" was still rising at epoch 8) |
| 3 | Unrelated answers fall (human sentence / shuffled y⁺ / random tokens) | −47 / −209 / −401 | −54 / −227 / −429 | −50 / −206 / −412 | ✅ |
| 4 | Hallucination: y⁺ⱼ keeps rising, the test answer falls | +80.6 / −67.4 | +80.7 / −78.3 | +81.7 / −71.3 | ✅ |
| 5 | DPO collapses y⁻ (and its rephrasings) | −104.9 | −97.0 | −112.2 | ✅ |
| 6 | Squeezing: y⁺ falls in DPO… | −16.5 | −14.8 | −19.0 | ✅ |
|   | …while y* per token rises | −0.49 → −0.31 | −0.44 → −0.35 | −0.49 → −0.31 | ✅ |

### SFT (findings 1–4)
![SFT](results/fig_sft.png)

- **(a)** y⁺ climbs.
- **(b)** y⁻ and the rephrasings ride up with y⁺ for 1–2 epochs, then fall.
- **(c)** The answer to *another* training question keeps rising on xᵤ, which is the hallucination channel, while an unseen test answer falls.
- **(d)** Unrelated responses only lose probability.

### Off-policy DPO (findings 5–6)
![DPO](results/fig_dpo.png)

- y⁻ and its rephrasings collapse. Every other response falls too, *including y⁺*.
- **(d)** The freed probability goes to the greedy output y*. This is the squeezing effect.

### Whole run
![Full](results/fig_full.png)

### Base vs Extend (SFT on both y⁺ and y⁻ before DPO; 1 seed)
![Extend](results/fig_extend.png)

- **Starting point:** with Extend, y⁻ starts DPO at about −20 instead of −123, so DPO no longer pushes on a response that is already very unlikely.
- **y⁺:** first rises (−20.8 → −19.0), stays above Base the whole time, and ends at −34.2 (Base: −37.0).
- **Squeezing:** weaker. y* per token ends at −0.38 (Base: −0.31).
- **Overall:** the fix helps, but y⁺ still ends below where it started.

## Why it happens (one line of maths)

Δ log π(y | x_o) = −η · 𝒜(x_o) · 𝒦(x_o, x_u) · 𝒢(x_u, y_u) + O(η²)

- **SFT:** 𝒢 = π − e_{y⁺}.
  - Responses that share a large kernel 𝒦 with y⁺ rise at first.
  - Once π(y⁺) is large, 𝒢 → 0 and the softmax term 𝒜 = I − 1πᵀ takes their probability away. That gives the rise-then-fall shape.
- **DPO:** 𝒢 = β(1−a)[(π − e_{y⁺}) − (π − e_{y⁻})].
  - Pushing down a y⁻ that is already unlikely gives Δlog π_j ∝ π_j − Σπ² + π_{y⁻}.
  - So only tokens above the bar Σπ² − π_{y⁻} gain, and that is mostly the argmax. This is squeezing.

## Run it yourself

```bash
pip install -r requirements.txt          # for CUDA, install torch from pytorch.org first
python download.py                       # Pythia-70M + hh-rlhf helpful-base (~16 MB)
python prepare_data.py                   # 320 train pairs, 32 probes, 32 test answers -> data/split.json
python run_experiment.py --pipeline base   --seed 0
python run_experiment.py --pipeline base   --seed 1
python run_experiment.py --pipeline base   --seed 2
python run_experiment.py --pipeline extend --seed 0
python make_plots.py                     # figures + results/verdicts.json
```

The step-by-step explanation is in [TUTORIAL.md](TUTORIAL.md).

## Settings

| | |
|---|---|
| model | EleutherAI/pythia-70m, fp32 |
| data | Anthropic/hh-rlhf, helpful-base; single-turn; question 4–40 words; answers 8–60 words |
| SFT | 8 epochs, AdamW, lr 1e-5, batch 4 (80 updates per epoch) |
| DPO | 8 epochs, AdamW, lr 5e-6, batch 4, β = 0.1, off-policy, frozen reference = the SFT model |
| probing | every 10 updates; greedy decoding up to 40 tokens |

## Files

```
download.py         downloads the model and data
prepare_data.py     builds data/split.json
data/rephrasings.json   Claude-written rephrasings for the 32 probing prompts
run_experiment.py   SFT + DPO with probing -> results/<pipeline>_seed<k>.json
make_plots.py       figures and automatic verdicts
results/            raw logs (JSON) and figures (PNG)
```

## Caveats

- **Scale:** this is a small model and a small dataset. The paper uses Pythia up to 2.8B and Qwen1.5. The *direction* of every curve matches the paper; the sizes do not have to.
- **Seeds:** Base was run with 3 seeds, which differ only in data order. Extend was run with 1 seed.
- **Rephrasings:** they were written by Claude, not ChatGPT.
- **"y⁺ per token"** in DPO panel (d) is the summed log π divided by the mean y⁺ length (34 tokens).
- **y\*** is regenerated at every probe, so its curve mixes two effects: the same text becoming more likely, and the model switching to a more confident text.
- **No win rates:** the paper's win-rate evaluation with a judge model is not done here.
