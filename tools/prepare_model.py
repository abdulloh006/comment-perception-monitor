"""Check the local DistilBERT v2 folder and store its decision threshold (used by setup.bat)."""
import json
import sys
from pathlib import Path

MODEL = Path(__file__).resolve().parents[1] / "models" / "toxicity-en"
THRESHOLD = 0.55  # best F1 on the validation set

cfg_path = MODEL / "config.json"
if not cfg_path.exists():
    print(f"[!] No model found in {MODEL}")
    sys.exit(1)

cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
weights = list(MODEL.glob("*.safetensors")) + list(MODEL.glob("pytorch_model*.bin"))
if not weights:
    print("[!] config.json found but no model weights (.safetensors or .bin). Copy the whole folder.")
    sys.exit(1)

if cfg.get("decision_threshold") != THRESHOLD:
    cfg["decision_threshold"] = THRESHOLD
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    print(f"[ok] decision_threshold set to {THRESHOLD}")
else:
    print(f"[ok] decision_threshold is {THRESHOLD}")
print(f"[ok] model ready: {MODEL}")
