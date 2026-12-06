# Mini-reproduction of "Learning Dynamics of LLM Finetuning", step by step

Goal: watch how log π(y | x) changes for many kinds of responses y while a small LLM is trained,
first with SFT and then with off-policy DPO, and check the paper's 6 findings.

Hardware used: a laptop GTX 1650 Ti (4 GB). The whole pipeline takes about 15–25 minutes.

---

## 0. Install (once)

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install transformers huggingface_hub safetensors matplotlib numpy
```

Check that the GPU is visible:

```powershell
python -c "import torch; print(torch.cuda.is_available())"
```

## 1. Download the model and data — `download.py`

* **Model:** `EleutherAI/pythia-70m` (70 M parameters, about 170 MB). It is the same family the paper uses (Pythia), just the smallest size.
* **Data:** `Anthropic/hh-rlhf`, file `helpful-base/train.jsonl.gz` (about 16 MB). Each line is one dialogue with a **chosen** and a **rejected** reply.

```powershell
python download.py
```

The model goes to the Hugging Face cache; the data is copied to `data/hh_helpful_train.jsonl.gz`.

## 2. Build the dataset — `prepare_data.py`

```powershell
python prepare_data.py
```

What it does:

1. Splits each dialogue at its last `Assistant:` turn → prompt **x**, chosen **y⁺**, rejected **y⁻**.
2. Keeps only single-turn, short examples (question 4–40 words, answers 8–60 words), so that a 70 M model on 4 GB can handle them.
3. Shuffles with a fixed seed and keeps **320 training pairs** and **32 test answers**.
4. The first **32 training prompts** are the *probing prompts* xᵤ, i.e. the questions on which we measure the model.

Output: `data/split.json`.

## 3. Write the rephrasings — `data/rephrasings.json`

The paper asks ChatGPT to rephrase y⁺ and y⁻. Here **Claude** wrote them. For each of the 32 probing prompts:

| key | meaning |
|---|---|
| `ps` | y⁺ reworded, same meaning (paper: y⁺_gpts) |
| `pf` | y⁺ with the same format, lightly reworded (paper: y⁺_gptf) |
| `ns` | y⁻ reworded, same meaning (paper: y⁻_gpts) |
| `nf` | y⁻ with the same format, lightly reworded (paper: y⁻_gptf) |

## 4. Train and probe — `run_experiment.py`

```powershell
python run_experiment.py --pipeline base   --seed 0
python run_experiment.py --pipeline extend --seed 0
```

**Probing set.** For each probing prompt xᵤ we keep 11 fixed responses:

| name in code | response | role in the paper |
|---|---|---|
| `y+` | the chosen answer we train on | finding 1 |
| `y-` | the rejected answer | finding 2 / 5 |
| `y+ gpts`, `y+ gptf`, `y- gpts`, `y- gptf` | the four rephrasings | finding 2 / 5 |
| `y+ j!=u` | the chosen answer of **another training** question | finding 4 (hallucination) |
| `y+ test` | the chosen answer of a **held-out** question | finding 4 |
| `y hum` | a random human sentence | finding 3 |
| `y+ urnd` | y⁺ with its words shuffled | finding 3 |
| `y rnd` | random tokens | finding 3 |
| `greedy` | the model's own greedy output y* (recomputed each time) | finding 6 |

**Score.** For each response we compute

  log π(y | x) = Σₗ log π(yₗ | x, y<ₗ)

i.e. the sum of the log-probabilities of its tokens, averaged over the 32 probing prompts.

**Stage 1, SFT (8 epochs).** Loss = −log π(y⁺ | x), AdamW, lr 1e-5, batch 4.
With `--pipeline extend` the model is trained on **both** (x, y⁺) and (x, y⁻), which is the paper's fix.

**Stage 2, off-policy DPO (8 epochs).** The reference model is a frozen copy of the SFT model.

  margin = [log π(y⁺) − log π_ref(y⁺)] − [log π(y⁻) − log π_ref(y⁻)],  loss = −log σ(β · margin), β = 0.1, lr 5e-6

**When we probe.** Every 10 updates (one epoch = 80 updates) the script scores all 11 responses and the greedy output. Results are saved to `results/<pipeline>_seed<k>.json`.

Running more seeds (`--seed 1`, `--seed 2`) gives the shaded mean ± std bands in the plots.

## 5. Plot — `make_plots.py`

```powershell
python make_plots.py
```

This produces:

* `results/fig_sft.png`: findings 1–4. Change in log π since the start of SFT, one panel per group.
* `results/fig_dpo.png`: findings 5–6. Change since the start of DPO.
* `results/fig_full.png`: the whole run in raw log-probabilities.
* `results/fig_extend.png`: Base vs Extend during DPO.
* `results/verdicts.json`: an automatic shape label for every curve (rise / fall / rise-then-fall), plus the epoch of its peak.

## 6. How to read the graphs, using the paper's maths

**One update:** Δlog π = −η 𝒜 𝒦 𝒢.

* **SFT:** 𝒢 = π − e_{y⁺}. Every response is pushed by an amount ∝ 𝒦(its own state, y⁺'s state).
  * Similar responses get a positive push early.
  * When π(y⁺) becomes large, 𝒢 shrinks, the softmax term 𝒜 takes over, and they fall. This is the **rise-then-fall**.
* **DPO:** 𝒢 = β(1−a)(π − e_{y⁺}) − β(1−a)(π − e_{y⁻}).
  * The negative push on a y⁻ that is already unlikely acts as **squeezing**: probability flows to the already most-likely y*.
  * As a result, even y⁺ can drop, while y* grows.
