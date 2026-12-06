# Step 3-4: SFT followed by off-policy DPO on Pythia-70M, probing the log-probability
# of many response types every few updates (a small-scale version of Section 4 of the paper).
#
#   python run_experiment.py --pipeline base     # SFT on (x, y+), then DPO
#   python run_experiment.py --pipeline extend   # SFT on (x, y+) and (x, y-), then the same DPO
import argparse, json, os, random, time
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM

ap = argparse.ArgumentParser()
ap.add_argument("--pipeline", default="base", choices=["base", "extend"])
ap.add_argument("--sft_epochs", type=int, default=8)
ap.add_argument("--dpo_epochs", type=int, default=8)
ap.add_argument("--sft_lr", type=float, default=1e-5)
ap.add_argument("--dpo_lr", type=float, default=5e-6)
ap.add_argument("--beta", type=float, default=0.1)
ap.add_argument("--batch", type=int, default=4)
ap.add_argument("--probe_every", type=int, default=10)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--n_train", type=int, default=320)
args = ap.parse_args()

here = os.path.dirname(os.path.abspath(__file__))
torch.manual_seed(args.seed); random.seed(args.seed)
dev = "cuda" if torch.cuda.is_available() else "cpu"
MODEL = "EleutherAI/pythia-70m"
tok = AutoTokenizer.from_pretrained(MODEL)
tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32).to(dev)

split = json.load(open(os.path.join(here, "data", "split.json"), encoding="utf-8"))
reph = json.load(open(os.path.join(here, "data", "rephrasings.json"), encoding="utf-8"))
train = split["train"][: args.n_train]
P = len(split["probe_idx"])                                   # 32 probed training prompts
enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
resp = lambda s: enc(" " + s.strip()) + [tok.eos_token_id]

# ---------- probing set: for each probed prompt x_u, a list of fixed responses ----------
g = random.Random(1)
probe = []
for i in split["probe_idx"]:
    t, r = train[i], reph[i]
    yp = resp(t["chosen"])
    words = t["chosen"].split(); g.shuffle(words)
    probe.append({
        "prompt": enc(t["prompt"]),
        "y+": yp, "y-": resp(t["rejected"]),
        "y+ gpts": resp(r["ps"]), "y+ gptf": resp(r["pf"]),
        "y- gpts": resp(r["ns"]), "y- gptf": resp(r["nf"]),
        "y+ j!=u": resp(train[P + i]["chosen"]),               # chosen answer of another TRAINING question
        "y+ test": resp(split["test_answers"][i]),             # chosen answer of a held-out question
        "y hum": resp(train[100 + i]["question"]),             # a random human sentence
        "y+ urnd": resp(" ".join(words)),                      # y+ with its words shuffled
        "y rnd": [g.randrange(1000, 50000) for _ in yp[:-1]] + [tok.eos_token_id],  # random tokens
    })
TYPES = [k for k in probe[0] if k != "prompt"]


def batch_logp(m, pairs, chunk=8):
    """Sum of log pi(y_l | x, y_<l) over response tokens, for a list of (prompt_ids, resp_ids)."""
    if len(pairs) > chunk:                                       # small chunks keep GPU memory low
        return torch.cat([batch_logp(m, pairs[i:i + chunk], chunk) for i in range(0, len(pairs), chunk)])
    ids = [p + r for p, r in pairs]
    L = max(map(len, ids))
    x = torch.full((len(ids), L), tok.pad_token_id, device=dev)
    mask = torch.zeros_like(x, dtype=torch.float)
    tgt = torch.zeros_like(x, dtype=torch.float)                 # 1 where the token is a response token
    for b, ((p, r), s) in enumerate(zip(pairs, ids)):
        x[b, : len(s)] = torch.tensor(s, device=dev)
        mask[b, : len(s)] = 1
        tgt[b, len(p): len(s)] = 1
    logits = m(input_ids=x, attention_mask=mask).logits[:, :-1]
    lp = torch.gather(F.log_softmax(logits.float(), -1), 2, x[:, 1:, None])[..., 0]
    return (lp * tgt[:, 1:]).sum(1)


@torch.no_grad()
def greedy(m, max_new=40):
    tok.padding_side = "left"
    texts = [tok.decode(p["prompt"]) for p in probe]
    b = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
    out = m.generate(**b, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.eos_token_id)
    tok.padding_side = "right"
    gens = []
    for row in out[:, b["input_ids"].shape[1]:].tolist():
        if tok.eos_token_id in row:
            row = row[: row.index(tok.eos_token_id) + 1]
        gens.append(row)
    return gens


@torch.no_grad()
def probe_all(m):
    m.eval()
    res = {}
    for k in TYPES:
        res[k] = batch_logp(m, [(p["prompt"], p[k]) for p in probe]).mean().item()
    gens = greedy(m)
    lg = batch_logp(m, [(p["prompt"], gn) for p, gn in zip(probe, gens)])
    res["greedy"] = lg.mean().item()                                          # summed log-prob of y*
    res["greedy_tok"] = (lg / torch.tensor([len(gn) for gn in gens], device=dev)).mean().item()  # per token
    res["greedy_len"] = sum(map(len, gens)) / len(gens)
    m.train()
    return res, tok.decode(gens[1])


log = {"args": vars(args), "types": TYPES + ["greedy"], "points": [], "samples": []}
step = 0


def record(stage, epoch, extra=None):
    r, sample = probe_all(model)
    log["points"].append({"stage": stage, "epoch": round(epoch, 3), "step": step, **r, **(extra or {})})
    return r, sample


# ---------------------------------- SFT ----------------------------------
sft_data = [(enc(t["prompt"]), resp(t["chosen"])) for t in train]
if args.pipeline == "extend":
    sft_data += [(enc(t["prompt"]), resp(t["rejected"])) for t in train]
opt = torch.optim.AdamW(model.parameters(), lr=args.sft_lr, weight_decay=0.0)
t0 = time.time()
r, s = record("sft", 0.0)
log["samples"].append({"stage": "start", "greedy_example": s})
steps_per_epoch = len(sft_data) // args.batch
for ep in range(args.sft_epochs):
    order = list(range(len(sft_data))); random.shuffle(order)
    for bi in range(steps_per_epoch):
        batch = [sft_data[j] for j in order[bi * args.batch:(bi + 1) * args.batch]]
        loss = -batch_logp(model, batch).mean()                   # L_SFT = -sum_l log pi(y_l | x, y_<l)
        opt.zero_grad(); loss.backward(); opt.step(); step += 1
        if step % args.probe_every == 0:
            record("sft", ep + (bi + 1) / steps_per_epoch, {"loss": loss.item()})
    print(f"[{args.pipeline}] SFT epoch {ep + 1}: y+ {log['points'][-1]['y+']:.1f}  y- {log['points'][-1]['y-']:.1f}  "
          f"greedy {log['points'][-1]['greedy']:.1f}  ({time.time() - t0:.0f}s)", flush=True)
r, s = record("sft", float(args.sft_epochs))
log["samples"].append({"stage": "after SFT", "greedy_example": s})

# ---------------------------------- off-policy DPO ----------------------------------
ref = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32).to(dev)
ref.load_state_dict(model.state_dict()); ref.eval()
for p_ in ref.parameters():
    p_.requires_grad_(False)
dpo_data = [(enc(t["prompt"]), resp(t["chosen"]), resp(t["rejected"])) for t in train]
opt = torch.optim.AdamW(model.parameters(), lr=args.dpo_lr, weight_decay=0.0)
steps_per_epoch = len(dpo_data) // args.batch
E0 = float(args.sft_epochs)
for ep in range(args.dpo_epochs):
    order = list(range(len(dpo_data))); random.shuffle(order)
    for bi in range(steps_per_epoch):
        batch = [dpo_data[j] for j in order[bi * args.batch:(bi + 1) * args.batch]]
        lp_c = batch_logp(model, [(p, c) for p, c, _ in batch])
        lp_r = batch_logp(model, [(p, r_) for p, _, r_ in batch])
        with torch.no_grad():
            rf_c = batch_logp(ref, [(p, c) for p, c, _ in batch])
            rf_r = batch_logp(ref, [(p, r_) for p, _, r_ in batch])
        margin = (lp_c - rf_c) - (lp_r - rf_r)
        loss = -F.logsigmoid(args.beta * margin).mean()          # L_DPO = -log sigma(beta * margin)
        opt.zero_grad(); loss.backward(); opt.step(); step += 1
        if step % args.probe_every == 0:
            record("dpo", E0 + ep + (bi + 1) / steps_per_epoch,
                   {"loss": loss.item(), "margin": margin.mean().item(),
                    "a": torch.sigmoid(args.beta * margin).mean().item()})
    print(f"[{args.pipeline}] DPO epoch {ep + 1}: y+ {log['points'][-1]['y+']:.1f}  y- {log['points'][-1]['y-']:.1f}  "
          f"greedy {log['points'][-1]['greedy']:.1f}  margin {log['points'][-1]['margin']:.1f}  ({time.time() - t0:.0f}s)", flush=True)
r, s = record("dpo", E0 + args.dpo_epochs)
log["samples"].append({"stage": "after DPO", "greedy_example": s})
out = os.path.join(here, "results", f"{args.pipeline}_seed{args.seed}.json")
json.dump(log, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("saved", out, f"total {time.time() - t0:.0f}s")
