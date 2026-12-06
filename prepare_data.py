# Step 2: select single-turn Anthropic-HH pairs and split them into a training set,
# 32 probing prompts (taken from the training set) and held-out test answers.
import gzip, json, random, os
here = os.path.dirname(os.path.abspath(__file__))
SEP = "\n\nAssistant:"

def split(text):
    i = text.rfind(SEP)
    return text[:i + len(SEP)], text[i + len(SEP):].strip()

rows = []
with gzip.open(os.path.join(here, "data", "hh_helpful_train.jsonl.gz"), "rt", encoding="utf-8") as f:
    for line in f:
        d = json.loads(line)
        p1, c = split(d["chosen"]); p2, r = split(d["rejected"])
        if p1 != p2 or p1.count("Human:") != 1 or c == r:
            continue
        q = p1.replace("\n\nHuman:", "").replace(SEP, "").strip()
        if not (4 <= len(q.split()) <= 40 and 8 <= len(c.split()) <= 60 and 8 <= len(r.split()) <= 60):
            continue
        rows.append({"prompt": p1, "question": q, "chosen": c, "rejected": r})

random.seed(0)
random.shuffle(rows)
train, test = rows[:320], rows[320:352]
probe_idx = list(range(32))                     # first 32 training pairs are probed
json.dump({"train": train, "test_answers": [t["chosen"] for t in test], "probe_idx": probe_idx},
          open(os.path.join(here, "data", "split.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("usable single-turn pairs:", len(rows), "| train:", len(train), "| test answers:", len(test))
for i in probe_idx:
    t = train[i]
    print(f"\n### {i}\nQ: {t['question']}\n+ {t['chosen']}\n- {t['rejected']}")
