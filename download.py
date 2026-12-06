# Downloads Pythia-70M (safetensors only) and the Anthropic-HH helpful-base train split.
from huggingface_hub import snapshot_download, hf_hub_download
import shutil, os
here = os.path.dirname(os.path.abspath(__file__))
p = snapshot_download("EleutherAI/pythia-70m", allow_patterns=["*.json", "*.safetensors", "*.txt"])
print("model at", p, os.listdir(p))
f = hf_hub_download("Anthropic/hh-rlhf", "helpful-base/train.jsonl.gz", repo_type="dataset")
shutil.copy(f, os.path.join(here, "data", "hh_helpful_train.jsonl.gz"))
print("data size MB", os.path.getsize(os.path.join(here, "data", "hh_helpful_train.jsonl.gz")) / 1e6)
