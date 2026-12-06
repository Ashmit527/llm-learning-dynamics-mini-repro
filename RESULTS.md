# Results

Base pipeline: 3 seeds (shaded = ±1 std). Extend: 1 seed. Numbers are changes in log π(y|x) summed over tokens, averaged over the 32 probe prompts (seed 0 / 1 / 2).

| finding | observed |
|---|---|
| SFT: y+ goes up | +93.3 / +96.2 / +94.0 |
| SFT: y- goes up then down | peak +10.7 / +10.6 / +10.9 at ~epoch 1, end −32.8 / −41.3 / −32.7 |
| SFT: unrelated text goes down (random tokens) | −401 / −429 / −412 |
| SFT: y+ of another train question keeps going up | +80.6 / +80.7 / +81.7 (held-out answer: −67.4 / −78.3 / −71.3) |
| DPO: y- collapses | −104.9 / −97.0 / −112.2 |
| DPO: y+ also goes down | −16.5 / −14.8 / −19.0 |
| DPO: greedy output gets more confident (per token) | −0.49→−0.31 / −0.44→−0.35 / −0.49→−0.31 |

All six trends from the paper show up. The rephrasings of y+ and y- also rise then fall in SFT, except "y+ same format", which was still rising at epoch 8.

## SFT

![SFT](results/fig_sft.png)

## DPO

![DPO](results/fig_dpo.png)

Panel (d) is per token. y+ per token is the summed log-prob divided by the mean y+ length (34 tokens).

## Whole run

![full](results/fig_full.png)

## Base vs Extend

![extend](results/fig_extend.png)

Extend (SFT on y+ and y-) starts DPO with y- at about −20 instead of −123. y+ stays above Base (−34.2 vs −37.0 at the end) and the greedy output sharpens less, but y+ still ends below where it started.

## Notes

- 70M model, so only the direction of the curves is comparable with the paper, not the sizes.
- The greedy output is regenerated at every probe, so its curve also includes the model switching to a different answer.
- No win-rate evaluation.
