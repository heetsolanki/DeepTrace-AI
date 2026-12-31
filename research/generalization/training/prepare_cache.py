"""Write the equalised images used by every run. Trains nothing.

    python -m research.generalization.training.prepare_cache

About 23,200 small JPEG files go to data/generalization/cache/ (ignored by Git).
An interrupted run can be restarted. Each source image is hashed before use.
"""

import io
import platform
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import PIL
from PIL import Image, features

from research.generalization.training.logo_data import (
    CACHE, CACHED_VIEWS, REPO_ROOT, ProtocolError, cache_file, equalised_jpeg,
    load_protocol, sha256_bytes, write_json, write_rows,
)


def prepare(root=REPO_ROOT, workers=8):
    root = Path(root)
    _, rows = load_protocol(root)
    for view in CACHED_VIEWS:
        (root / CACHE / view).mkdir(parents=True, exist_ok=True)
        if (root / CACHE / view / "index.csv").exists():
            raise FileExistsError(f"The {view} cache is already complete.")

    def convert(row):
        data = (root / row["path"]).read_bytes()
        if sha256_bytes(data) != row["sha256"]:
            raise ProtocolError(f"Image differs from the manifest: {row['path']}")
        with Image.open(io.BytesIO(data)) as image:
            image.load()
            result = {}
            for view, bottleneck in CACHED_VIEWS.items():
                encoded = equalised_jpeg(image, bottleneck)
                cache_file(root, view, row).write_bytes(encoded)
                result[view] = sha256_bytes(encoded)
        return result

    hashes = []
    with ThreadPoolExecutor(workers) as pool:
        for count, result in enumerate(pool.map(convert, rows), start=1):
            hashes.append(result)
            if count % 1000 == 0 or count == len(rows):
                print(f"Equalised {count}/{len(rows)}", flush=True)
    for view in CACHED_VIEWS:
        write_rows(root / CACHE / view / "index.csv", [
            {"sha256": row["sha256"], "cached_sha256": result[view]}
            for row, result in zip(rows, hashes)
        ])
    write_json(root / CACHE / "cache_info.json", {
        "images": len(rows), "views": list(CACHED_VIEWS),
        "pillow": PIL.__version__, "libjpeg": features.version("jpg"),
        "python": platform.python_version(),
    })


if __name__ == "__main__":
    prepare()
