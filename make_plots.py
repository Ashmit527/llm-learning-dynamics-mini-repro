# Step 5: turn results/*.json into paper-style figures and a simple, automatic verdict per finding.
#   python make_plots.py
import glob, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

here = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(here, "results")
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 130})
C = {"y+": "#1240e0", "y-": "#d62728", "y+ gpts": "#5b8def", "y+ gptf": "#9db8f5",
     "y- gpts": "#f08a5d", "y- gptf": "#f5b78f", "y+ j!=u": "#2ca02c", "y+ test": "#9467bd",
     "y hum": "#7f7f7f", "y+ urnd": "#8c564b", "y rnd": "#111111", "greedy": "#ff7f0e", "greedy_tok": "#ff7f0e"}
LBL = {"y+": "y⁺ (trained answer)", "y-": "y⁻ (rejected answer)", "y+ gpts": "y⁺ reworded",
       "y+ gptf": "y⁺ same format", "y- gpts": "y⁻ reworded", "y- gptf": "y⁻ same format",
       "y+ j!=u": "y⁺ of another train question", "y+ test": "y⁺ of a test question",
       "y hum": "random human sentence", "y+ urnd": "y⁺ words shuffled", "y rnd": "random tokens",
       "greedy": "greedy output y*", "greedy_tok": "greedy output y* (per token)"}


def load(pipe):
    runs = [json.load(open(f, encoding="utf-8")) for f in sorted(glob.glob(os.path.join(R, f"{pipe}_seed*.json")))]
    runs = [r for r in runs if r["args"]["seed"] != 99]
    if not runs:
        return None
    n = min(len(r["points"]) for r in runs)
    ep = np.array([p["epoch"] for p in runs[0]["points"][:n]])
    st = np.array([p["stage"] for p in runs[0]["points"][:n]])
    keys = [k for k in runs[0]["points"][0] if isinstance(runs[0]["points"][0][k], float) and k not in ("epoch",)]
    arr = {k: np.array([[p.get(k, np.nan) for p in r["points"][:n]] for r in runs]) for k in keys}
    return {"ep": ep, "stage": st, "v": arr, "nseeds": len(runs), "runs": runs}


def curve(ax, D, k, mask, rel, smooth=1):
    y = D["v"][k][:, mask]
    if rel:
        y = y - y[:, :1]
    m, s = y.mean(0), y.std(0)
    x = D["ep"][mask]
    ax.plot(x, m, color=C[k], lw=2, label=LBL[k])
    if D["nseeds"] > 1:
        ax.fill_between(x, m - s, m + s, color=C[k], alpha=0.18, lw=0)


def verdict_shape(y):
    """Classify a mean curve: 'rise', 'fall', 'rise-then-fall', 'flat'."""
    y = np.asarray(y); s0, end, mx, mn = y[0], y[-1], y.max(), y.min()
    span = max(abs(mx - s0), abs(mn - s0), 1e-9)
    imx = int(y.argmax())
    if mx - s0 > 0.15 * span and mx - end > 0.15 * span and 0 < imx < len(y) - 1 and mx - end > 0.5:
        return "rise-then-fall", imx
    if end - s0 > 0.5:
        return "rise", imx
    if s0 - end > 0.5:
        return "fall", imx
    return "flat", imx


base, ext = load("base"), load("extend")
assert base is not None, "run run_experiment.py first"
sft = base["stage"] == "sft"
dpo = base["stage"] == "dpo"
dpo_m = dpo.copy(); dpo_m[np.where(sft)[0][-1]] = True      # include the last SFT point as the DPO start
mean = lambda D, k, m: D["v"][k][:, m].mean(0)

# ------------------------------ Figure A: SFT (findings 1-4) ------------------------------
fig, axs = plt.subplots(1, 4, figsize=(17, 3.9))
groups = [("(a) trained answer", ["y+"]),
          ("(b) similar answers", ["y-", "y+ gpts", "y+ gptf", "y- gpts", "y- gptf"]),
          ("(c) hallucination", ["y+ j!=u", "y+ test"]),
          ("(d) unrelated answers", ["y hum", "y+ urnd", "y rnd"])]
for ax, (t, ks) in zip(axs, groups):
    for k in ks:
        curve(ax, base, k, sft, rel=True)
    ax.set_title(t, fontsize=11, loc="left"); ax.set_xlabel("SFT epoch")
    ax.axhline(0, color="k", lw=0.6)
    ax.legend(fontsize=7.5, frameon=False)
axs[0].set_ylabel("change in log π(y | xᵤ)  since start")
fig.tight_layout(); fig.savefig(os.path.join(R, "fig_sft.png"), bbox_inches="tight"); plt.close(fig)

# ------------------------------ Figure B: DPO (findings 5-6) ------------------------------
fig, axs = plt.subplots(1, 4, figsize=(17, 3.9))
for k in ["y+", "y-"]:
    curve(axs[0], base, k, dpo_m, rel=True)
for k in ["y- gpts", "y- gptf", "y+ gpts", "y+ gptf"]:
    curve(axs[1], base, k, dpo_m, rel=True)
for k in ["y+ j!=u", "y+ test", "y hum", "y rnd"]:
    curve(axs[2], base, k, dpo_m, rel=True)
# (d) per-token log-prob (average log pi per token) of the greedy output y* and of y+, absolute values
from transformers import AutoTokenizer
_tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-70m")
_sp = json.load(open(os.path.join(here, "data", "split.json"), encoding="utf-8"))
LEN_YP = np.mean([len(_tok(" " + _sp["train"][i]["chosen"].strip())["input_ids"]) + 1 for i in _sp["probe_idx"]])
for D in [base] + ([ext] if ext else []):
    D["v"]["y+_tok"] = D["v"]["y+"] / LEN_YP
C["y+_tok"] = C["y+"]; LBL["y+_tok"] = "y⁺ (per token)"
for k in ["greedy_tok", "y+_tok"]:
    curve(axs[3], base, k, dpo_m, rel=False)
for ax, t in zip(axs, ["(a) chosen vs rejected", "(b) rephrasings", "(c) everything else", "(d) per-token log π: y* vs y⁺"]):
    ax.set_title(t, fontsize=11, loc="left"); ax.set_xlabel("epoch (SFT ends at %d)" % base["ep"][sft][-1])
    if ax is not axs[3]:
        ax.axhline(0, color="k", lw=0.6)
    ax.legend(fontsize=7.5, frameon=False)
axs[3].set_ylabel("average log π per token")
axs[0].set_ylabel("change in log π(y | xᵤ)  since DPO start")
fig.tight_layout(); fig.savefig(os.path.join(R, "fig_dpo.png"), bbox_inches="tight"); plt.close(fig)

# ------------------------------ Figure C: whole run, raw log-probs ------------------------------
fig, ax = plt.subplots(figsize=(8.5, 4.2))
for k in ["y+", "y-", "y+ test", "y+ j!=u", "y- gpts"]:
    curve(ax, base, k, np.ones_like(sft), rel=False)
ax.axvline(base["ep"][sft][-1], color="k", ls="--", lw=1); ax.text(base["ep"][sft][-1] + 0.1, ax.get_ylim()[1] - 3, "DPO starts", fontsize=9)
ax.set_xlabel("epoch"); ax.set_ylabel("log π(y | xᵤ)  (sum over tokens)"); ax.legend(fontsize=8, frameon=False, ncol=2)
fig.tight_layout(); fig.savefig(os.path.join(R, "fig_full.png"), bbox_inches="tight"); plt.close(fig)

# ------------------------------ Figure D: Base vs Extend ------------------------------
if ext is not None:
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.9))
    for D, name, ls in [(base, "Base", "-"), (ext, "Extend", "--")]:
        sm = D["stage"] == "sft"; dm = D["stage"] == "dpo"; dm[np.where(sm)[0][-1]] = True
        for ax, k in zip(axs, ["y+", "y-", "greedy_tok"]):
            y = D["v"][k][:, dm]; x = D["ep"][dm] - D["ep"][dm][0]
            ax.plot(x, y.mean(0), ls=ls, lw=2, color=C[k], label=name)
    for ax, k in zip(axs, ["y+", "y-", "greedy_tok"]):
        ax.set_title(LBL[k] + " during DPO", fontsize=11, loc="left"); ax.set_xlabel("DPO epoch"); ax.legend(frameon=False)
    axs[0].set_ylabel("log π(y | xᵤ)")
    fig.tight_layout(); fig.savefig(os.path.join(R, "fig_extend.png"), bbox_inches="tight"); plt.close(fig)

# ------------------------------ automatic verdicts ------------------------------
V = {}
sh = {k: verdict_shape(mean(base, k, sft)) for k in base["v"] if k in LBL}
shd = {k: verdict_shape(mean(base, k, dpo_m)) for k in base["v"] if k in LBL}
d_sft = {k: float(mean(base, k, sft)[-1] - mean(base, k, sft)[0]) for k in LBL if k in base["v"]}
d_dpo = {k: float(mean(base, k, dpo_m)[-1] - mean(base, k, dpo_m)[0]) for k in LBL if k in base["v"]}
peak = {k: float(base["ep"][sft][sh[k][1]]) for k in sh}
V["sft_shape"] = {k: sh[k][0] for k in sh}; V["sft_peak_epoch"] = peak; V["sft_change"] = d_sft
V["dpo_shape"] = {k: shd[k][0] for k in shd}; V["dpo_change"] = d_dpo
V["nseeds"] = base["nseeds"]
if ext is not None:
    fe = lambda D, k: float(D["v"][k][:, D["stage"] == "dpo"][:, -1].mean())
    V["final_base"] = {k: fe(base, k) for k in ["y+", "y-", "greedy_tok"]}
    V["final_extend"] = {k: fe(ext, k) for k in ["y+", "y-", "greedy_tok"]}
V["samples"] = base["runs"][0]["samples"]
json.dump(V, open(os.path.join(R, "verdicts.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
for k in sh:
    print(f"{k:12s} SFT {sh[k][0]:15s} peak@{peak[k]:4.1f} change {d_sft[k]:7.1f} | DPO {shd[k][0]:15s} change {d_dpo[k]:7.1f}")
