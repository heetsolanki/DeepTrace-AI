"""Try Experiments 9, 15 and 16 on images from current AI tools.

    python -m research.generalization.training.score_modern

Put the original files in data/modern_diagnostic/<gemini|chatgpt|flux|real>/.
This is a small development check, not a test of accuracy.
"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from research.generalization.training.logo_data import (
    GEN, REPO_ROOT, load_protocol, sha256_file, write_json, write_rows,
)
from research.generalization.training.metrics import auc, threshold_at_fpr
from research.generalization.training.pair_data import VARIANTS, load_exp15, pair_sources, view_for
from research.generalization.training import robust
from research.generalization.training.score_pairs import load_variant
from research.generalization.training.train_pairs import is_complete, score_files

FOLDER = Path("data/modern_diagnostic")
TYPES = {".jpg", ".jpeg", ".png", ".webp"}


def collect(root):
    groups = {}
    for folder in sorted((Path(root) / FOLDER).iterdir()):
        files = sorted(p for p in folder.rglob("*") if p.suffix.lower() in TYPES)
        if folder.is_dir() and files:
            groups[folder.name.lower()] = files
    if "real" not in groups or len(groups) < 2:
        raise FileNotFoundError("Add a 'real' folder and at least one AI tool folder.")
    digests = [sha256_file(p) for files in groups.values() for p in files]
    if len(set(digests)) != len(digests):
        raise ValueError("The same image appears more than once.")
    return groups


def production_scores(paths):
    """Experiment 9 exactly as the application runs it, full image and face."""
    from backend.services.inference import EXPERIMENT9_MODEL_PATH, DeepfakeDetector

    detector = DeepfakeDetector(EXPERIMENT9_MODEL_PATH)
    full, face = [], []
    for path in paths:
        with Image.open(path) as image:
            result = detector.predict_image_views(image)
        full.append(result["full_image"]["fake_probability"])
        value = result["face_analysis"]["fake_probability"]
        face.append(np.nan if value is None else value)
    return {"exp9_full_image": (np.array(full), 0.5), "exp9_face": (np.array(face), 0.5)}


def summarise(groups, scored):
    labels = np.concatenate([[name] * len(files) for name, files in groups.items()])
    table = {}
    for model, (values, threshold) in scored.items():
        usable = np.isfinite(values)
        real = values[usable & (labels == "real")]
        table[model] = {"real_photos_wrongly_flagged": [int((real >= threshold).sum()), len(real)]}
        for name in groups:
            if name != "real":
                fake = values[usable & (labels == name)]
                table[model][name] = {
                    "caught": [int((fake >= threshold).sum()), len(fake)],
                    "roc_auc": auc(fake, real) if len(fake) and len(real) else None,
                }
    return table


def main():
    root = REPO_ROOT
    groups = collect(root)
    paths = [path for files in groups.values() for path in files]
    scored = production_scores(paths)
    config, config_sha = load_exp15(root)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, rows = load_protocol(root)
    val = [root / r["path"] for r in pair_sources(rows, "val")]
    candidates = {
        f"exp{variant}": ({s: load_variant(root, variant, s, config_sha) for s in config["seeds"]}, view_for(variant))
        for variant in VARIANTS
    }
    later, later_sha = robust.load_config(root)
    if all(is_complete(robust.paths_for(root, s)[0]) for s in later["seeds"]):
        candidates["exp16"] = (
            {s: robust.load_model(root, s, later_sha) for s in later["seeds"]}, robust.crop_view)
    for name, (models, view) in candidates.items():
        models = {s: model.to(device) for s, model in models.items()}
        on_val = score_files(models, val, view, device)
        values = score_files(models, paths, view, device)
        scored[name] = (
            np.mean(list(values.values()), axis=0),
            threshold_at_fpr(np.mean(list(on_val.values()), axis=0)),
        )
    table = summarise(groups, scored)
    folder = root / GEN / "results" / "modern_diagnostic"
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    write_json(folder / f"summary_{stamp}.json", table)
    write_rows(folder / f"scores_{stamp}.csv", [
        {"image_sha256": sha256_file(path), "group": path.relative_to(root / FOLDER).parts[0].lower(),
         **{name: repr(float(values[i])) for name, (values, _) in scored.items()}}
        for i, path in enumerate(paths)
    ])
    for model, result in table.items():
        wrong, total = result.pop("real_photos_wrongly_flagged")
        caught = ", ".join(f"{n} {r['caught'][0]}/{r['caught'][1]}" for n, r in result.items())
        print(f"{model:<17} caught: {caught}; real photos wrongly flagged: {wrong}/{total}")


if __name__ == "__main__":
    main()
