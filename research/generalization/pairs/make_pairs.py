"""Make matched pairs: real photos and copies passed through an autoencoder.

Run with the separate environment described in RUN_EXPERIMENT_15.md:

    python -m research.generalization.pairs.make_pairs
"""

import io
import platform
from pathlib import Path

import PIL
import numpy as np
import torch
from PIL import Image

from research.generalization.training.logo_data import (
    REPO_ROOT, ProtocolError, load_protocol, sha256_bytes, sha256_file,
    write_json, write_rows,
)
from research.generalization.training.pair_data import (
    PAIRS, base_image, encode, load_exp15, pair_path, pair_recipe, pair_sources,
)


def load_autoencoder(settings, device):
    import diffusers
    import safetensors.torch  # noqa: F401  diffusers uses it without importing it
    from diffusers import AutoencoderKL
    from huggingface_hub import hf_hub_download

    weights = hf_hub_download(
        settings["autoencoder"], "diffusion_pytorch_model.safetensors",
        revision=settings["autoencoder_revision"],
    )
    model = AutoencoderKL.from_pretrained(
        settings["autoencoder"], revision=settings["autoencoder_revision"],
        use_safetensors=True, torch_dtype=torch.float32,
    ).to(device).eval()
    info = {"weights_sha256": sha256_file(weights), "diffusers": diffusers.__version__}
    return reconstructor(model, device), info


def reconstructor(model, device):
    @torch.inference_mode()
    def copy(image):
        pixels = torch.from_numpy(np.array(image)).to(device).permute(2, 0, 1)[None]
        latent = model.encode(pixels.float() / 127.5 - 1).latent_dist.mode()
        result = model.decode(latent).sample[0]
        if not torch.isfinite(result).all():
            raise RuntimeError("The autoencoder produced a non-finite image.")
        result = ((result.clamp(-1, 1) + 1) * 127.5).round().byte()
        return Image.fromarray(result.permute(1, 2, 0).cpu().numpy())
    return copy


def make(root, copy, info, log=print):
    root = Path(root)
    config, config_sha = load_exp15(root)
    protocol, rows = load_protocol(root)
    if (root / PAIRS / "index.csv").exists():
        raise FileExistsError("The pairs are already complete.")
    for kind in ("real", "fake"):
        (root / PAIRS / kind).mkdir(parents=True, exist_ok=True)
    sources = pair_sources(rows, "train") + pair_sources(rows, "val")
    index = []
    for count, row in enumerate(sources, start=1):
        data = (root / row["path"]).read_bytes()
        if sha256_bytes(data) != row["sha256"]:
            raise ProtocolError(f"Image differs from the manifest: {row['path']}")
        size, quality = pair_recipe(row, config["pairs"]["seed"])
        with Image.open(io.BytesIO(data)) as image:
            base = base_image(image, size)
        entry = {"sha256": row["sha256"], "source": row["source"],
                 "partition": row["partition"], "size": size, "quality": quality}
        for kind, image in (("real", base), ("fake", copy(base))):
            if image.size != (size, size):
                raise RuntimeError("The copy does not have the same size as its photo.")
            encoded = encode(image, quality)
            pair_path(root, kind, row["sha256"]).write_bytes(encoded)
            entry[f"{kind}_sha256"] = sha256_bytes(encoded)
        index.append(entry)
        if count % 200 == 0 or count == len(sources):
            log(f"Made {count}/{len(sources)} pairs", flush=True)
    write_rows(root / PAIRS / "index.csv", index)
    write_json(root / PAIRS / "pairs_info.json", {
        "pairs": len(index), "config_sha256": config_sha,
        "manifest_sha256": protocol["manifest_sha256"],
        "autoencoder": config["pairs"]["autoencoder"],
        "autoencoder_revision": config["pairs"]["autoencoder_revision"],
        "index_sha256": sha256_file(root / PAIRS / "index.csv"),
        "pillow": PIL.__version__, "torch": torch.__version__,
        "python": platform.python_version(), **info,
    })


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available in this environment.")
    config, _ = load_exp15(REPO_ROOT)
    torch.use_deterministic_algorithms(True, warn_only=True)
    copy, info = load_autoencoder(config["pairs"], torch.device("cuda"))
    make(REPO_ROOT, copy, info)


if __name__ == "__main__":
    main()
