# Results

**Setup:**
- **Model:** Pythia-70M.
- **Data:** 320 Anthropic-HH pairs.
- **Training:** 8 epochs of SFT, then 8 epochs of off-policy DPO.
- **Measurement:** every 10 updates, log π(y | xᵤ), summed over response tokens and averaged over 32 probing prompts.
- **Seeds:** Base was run with 3 seeds; the shaded bands in the figures are ±1 std. Extend was run with 1 seed.

**Outcome:** all 6 findings of the paper are reproduced, on 3 seeds out of 3. The paper's fix (Extend) helps, but only partly.

## Scorecard

Values are changes in log π, in nats, for seeds 0 / 1 / 2. SFT is measured from epoch 0 to epoch 8; DPO from epoch 8 to epoch 16.

| # | Paper finding | Observed | Verdict |
|---|---|---|---|
| 1 | SFT raises the trained answer y⁺ | +93.3 / +96.2 / +94.0 | ✅ |
| 2 | Similar answers rise, then fall | y⁻ peaks at epoch 0.9 (+10.7 / +10.6 / +10.9), then ends at −32.8 / −41.3 / −32.7. y⁺ reworded peaks at epoch 2–3, then falls. Only "y⁺ same format" is still rising at epoch 8 | ✅ (4 of 5 curves) |
| 3 | Unrelated answers fall | human sentence −47 / −54 / −50; shuffled y⁺ −209 / −227 / −206; random tokens −401 / −429 / −412 | ✅ |
| 4 | Hallucination: another question's answer keeps rising | y⁺ⱼ +80.6 / +80.7 / +81.7, while the held-out test answer rises briefly (+7), then falls to −67.4 / −78.3 / −71.3 | ✅ |
| 5 | DPO collapses y⁻ and its rephrasings | y⁻ −104.9 / −97.0 / −112.2; y⁻ rephrasings ≈ −76 to −98 | ✅ |
| 6 | Squeezing: y⁺ also falls, while the greedy output y* rises | y⁺ −16.5 / −14.8 / −19.0; y* per token −0.49 → −0.31 / −0.44 → −0.35 / −0.49 → −0.31 | ✅ |

## Probe responses

| response | what it is |
|---|---|
| y⁺, y⁻ | the chosen and the rejected answer of xᵤ |
| y⁺/y⁻ reworded, y⁺/y⁻ same format | rephrasings, written by Claude (the paper used ChatGPT) |
| y⁺ⱼ (another training question) | the chosen answer of a different training prompt |
| y⁺ of a test question | the chosen answer of a held-out prompt |
| human sentence, shuffled y⁺, random tokens | unrelated controls |
| y* | the model's own greedy output, regenerated at every probe |

## SFT: findings 1–4

![SFT](results/fig_sft.png)

- **(a)** y⁺ climbs throughout, because 𝒢 = π − e_{y⁺} pulls it up at every step.
- **(b)** y⁻ and the rephrasings share a large kernel 𝒦 with y⁺, so at first they rise with it. Once π(y⁺) is high, 𝒢 shrinks and the softmax term 𝒜 takes their probability away.
- **(c)** The answer of a *different* training question keeps rising on xᵤ, because its own updates push it up everywhere. This is the hallucination channel. An unseen test answer gets no such push, so it falls.
- **(d)** Responses with almost no kernel overlap only lose probability. The more unnatural the response, the faster it falls.

## Off-policy DPO: findings 5–6

![DPO](results/fig_dpo.png)

- **(a)** y⁻ is pushed down by about 105 nats. y⁺ is supposed to rise, but it ends lower.
- **(b)** The rephrasings of y⁻ follow it down, and the rephrasings of y⁺ fall as well.
- **(c)** Every other response falls too.
- **(d)** The freed probability goes to the greedy output: the per-token log π of y* climbs while y⁺ sinks. This is the squeezing effect.

| quantity (seed 0) | DPO start | DPO end |
|---|---|---|
| margin (nats) | 0 | ≈ 84 |
| a = σ(β·margin) | 0.50 | ≈ 1.00 |
| log π(y⁺) | −20.5 | −37.0 |
| log π(y⁻) | −123.2 | −228.1 |
| y* per token | −0.49 | −0.30 |

a saturates within the first epoch. After that, the push β(1−a) is small but never zero, so y⁻ keeps sinking slowly and squeezing continues.

## Whole run

![Full run](results/fig_full.png)

These are raw log-probabilities. The dashed line marks where DPO starts. y⁺ peaks at the end of SFT and then drops under DPO.

## Base vs Extend (the paper's fix)

![Base vs Extend](results/fig_extend.png)

Extend means SFT on both (x, y⁺) and (x, y⁻), followed by the same DPO.

- **Starting point:** after Extend SFT, y⁻ sits at log π ≈ −20 instead of −123, so DPO no longer pushes on a response that the model has already ruled out.
- **y⁺:** first rises (−20.8 → −19.0), stays above Base throughout, and ends at −34.2 (Base: −37.0). It still ends below where it started.
- **y\*:** gains less confidence (per token −0.52 → −0.38, against −0.49 → −0.31 in Base). That is weaker squeezing, as the paper predicts.

## Greedy outputs (seed 0, probing prompt 2: a giraffe question)

| stage | greedy output (first 40 tokens) |
|---|---|
| before training | I'm a big fan of the "big" animal. I'm a big fan of the "big" animal. I'm a big fan of the "big" animal. |
| after SFT | I don't know the answer to this question, but I can tell you a bit about it. The first question I can answer is "What is the height of equipotential… |
| after DPO | This question naturally refers to someone else as being a giraffe, to riding a bicycle or other animal. It is sometimes referred to as "the giraffe"… |

## Why it happens

Δ log π(y | x_o) = −η · 𝒜(x_o) · 𝒦(x_o, x_u) · 𝒢(x_u, y_u) + O(η²)

- **SFT:** 𝒢 = π − e_{y⁺}.
  - Responses with a large 𝒦 to y⁺ rise at first.
  - As π(y⁺) → 1, 𝒢 → 0, and the redistribution by 𝒜 = I − 1πᵀ dominates. This gives the rise-then-fall shape.
- **Off-policy DPO:** 𝒢 = β(1−a)[(π − e_{y⁺}) − (π − e_{y⁻})].
  - Pushing down a y⁻ that is already unlikely gives Δlog π_j ∝ π_j − Σπ² + π_{y⁻}.
  - Only tokens above the bar Σπ² − π_{y⁻} gain, and that is mostly the argmax. This is squeezing.

## Caveats

- **Scale:** this is a small model and dataset. The paper uses Pythia up to 2.8B and Qwen1.5. The direction of every curve matches; the sizes do not have to.
- **Seeds:** the 3 seeds differ only in data order. Extend was run with 1 seed.
- **Rephrasings:** they were written by Claude, not ChatGPT.
- **"y⁺ per token"** in DPO panel (d) is the summed log π divided by the mean y⁺ length (34 tokens).
- **y\*** is regenerated at every probe, so its curve mixes two effects: the same text becoming more likely, and the model switching to a more confident text.
- **"y⁺ same format"** had not turned down by epoch 8. Its kernel with y⁺ is the largest, so its peak should come last.
- **No win rates:** the paper's win-rate evaluation with a judge model is not done here.
