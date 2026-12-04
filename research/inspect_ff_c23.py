
from collections import Counter
from pathlib import PurePosixPath

from kaggle.api.kaggle_api_extended import KaggleApi

DATASET = "xdxd003/ff-c23"

api = KaggleApi()
api.authenticate()

print("=" * 60)
print("DEEPTRACE AI - EXPERIMENT 7")
print("Kaggle FF-C23 Dataset Inspection")
print("=" * 60)

all_files = []
page_token = None

while True:
    response = api.dataset_list_files(
        DATASET,
        page_size=1000,
        page_token=page_token,
    )

    files = response.files or []
    all_files.extend(files)

    print(f"Files collected: {len(all_files)}")

    next_token = getattr(
        response, "next_page_token", None
    )

    if not next_token:
        break

    if next_token == page_token:
        raise RuntimeError(
            "Pagination did not advance."
        )

    page_token = next_token

categories = Counter()
extensions = Counter()
total_bytes = 0
unknown_sizes = 0

for file in all_files:
    path = PurePosixPath(file.name)

    if len(path.parts) >= 2:
        categories[path.parts[1]] += 1

    extensions[path.suffix.lower()] += 1

    size = getattr(file, "total_bytes", None)

    if size is None:
        unknown_sizes += 1
    else:
        total_bytes += int(size)

print("\nTotal files:", len(all_files))

print("\nCategories:")
for category, count in categories.most_common():
    print(f"  {category}: {count}")

print("\nExtensions:")
for extension, count in extensions.most_common():
    print(f"  {extension}: {count}")

print(
    "\nSize of files with available metadata:",
    f"{total_bytes / (1024 ** 3):.2f} GB"
)

print("Files without size metadata:", unknown_sizes)

print("\nInspection complete.")
