"""Put DistilBERT v2 into models/toxicity-en and store its decision threshold (used by setup.bat).

If the folder is missing, it looks for the model downloaded from Google Drive (a folder or the .zip that
Drive makes) in Downloads, on the Desktop and on drive E:, copies it in place, and only asks when nothing is found.
"""
import json
import os
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "models" / "toxicity-en"
THRESHOLD = 0.55  # best F1 on the validation set


def is_model(folder: Path) -> bool:
    cfg = folder / "config.json"
    if not cfg.is_file():
        return False
    try:
        model_type = json.loads(cfg.read_text(encoding="utf-8")).get("model_type")
    except (OSError, ValueError):
        return False
    weights = list(folder.glob("*.safetensors")) + list(folder.glob("pytorch_model*.bin"))
    return model_type == "distilbert" and bool(weights)


def search_roots():
    home = Path(os.environ.get("USERPROFILE", Path.home()))
    roots = [home / "Downloads", home / "Desktop", Path("E:/")]
    return [r for r in roots if r.exists()]


def find_folder():
    for root in search_roots():
        for dirpath, dirnames, _ in os.walk(root):
            depth = len(Path(dirpath).relative_to(root).parts)
            dirnames[:] = [d for d in dirnames if not d.startswith((".", "$")) and d not in
                           ("node_modules", "anaconda", "envs", "hf-cache", "comment-perception-monitor")]
            if depth >= 3:
                dirnames[:] = []
            p = Path(dirpath)
            if "distilbert" in p.name.lower() and is_model(p):
                return p
    return None


def zip_candidates():
    zips = []
    for root in search_roots():
        try:
            folders = [root] + [d for d in root.iterdir() if d.is_dir() and not d.name.startswith((".", "$"))]
        except OSError:
            folders = [root]
        for folder in folders:
            try:
                zips += [z for z in folder.glob("*.zip") if "distilbert" in z.name.lower()]
            except OSError:
                pass
    return sorted(zips, key=lambda f: f.stat().st_mtime, reverse=True)


def find_zip():
    for z in zip_candidates():
        tmp = Path(tempfile.mkdtemp())
        try:
            zipfile.ZipFile(z).extractall(tmp)
        except (zipfile.BadZipFile, OSError):
            continue
        for cfg in tmp.rglob("config.json"):
            if is_model(cfg.parent):
                return cfg.parent, z
    return None, None


def install(src: Path, label: str):
    print(f"[..] Copying the model from {label}")
    if TARGET.exists():
        shutil.rmtree(TARGET)
    shutil.copytree(src, TARGET)


def main():
    if not is_model(TARGET):
        src = find_folder()
        if src:
            install(src, src)
        else:
            src, z = find_zip()
            if src:
                install(src, z)
            else:
                print("Could not find the model (folder or Drive .zip) in Downloads, on the Desktop or on E:.")
                print("Drag the distilbert-v2 folder into this window and press Enter,")
                print("or press Enter alone to skip (the app then uses the public Detoxify model).")
                answer = input("Folder: ").strip().strip('"')
                if not answer:
                    print("[--] Skipped. Run setup.bat again later to add the model.")
                    return 0
                src = Path(answer)
                if not is_model(src):
                    print(f"[!] {src} is not the DistilBERT v2 folder (needs config.json and the weights).")
                    return 1
                install(src, src)

    cfg_path = TARGET / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if cfg.get("decision_threshold") != THRESHOLD:
        cfg["decision_threshold"] = THRESHOLD
        cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    print(f"[ok] DistilBERT v2 ready in {TARGET} (threshold {THRESHOLD})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
