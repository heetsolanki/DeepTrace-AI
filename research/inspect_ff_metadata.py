
from pathlib import Path, PurePosixPath

import pandas as pd
from kaggle.api.kaggle_api_extended import KaggleApi

DATASET = "xdxd003/ff-c23"
OUTPUT = Path("data/ff_c23_metadata")

OUTPUT.mkdir(parents=True, exist_ok=True)

api = KaggleApi()
api.authenticate()

all_files = []
page_token = None

while True:
    response = api.dataset_list_files(
        DATASET,
        page_size=1000,
        page_token=page_token,
    )

    all_files.extend(response.files or [])

    next_token = getattr(
        response, "next_page_token", None
    )

    if not next_token:
        break

    if next_token == page_token:
        raise RuntimeError(
            "Pagination did not advance"
        )

    page_token = next_token

csv_files = [
    file.name
    for file in all_files
    if file.name.lower().endswith(".csv")
]

print("=" * 60)
print("DEEPTRACE AI - EXPERIMENT 7")
print("FF-C23 Metadata Inspection")
print("=" * 60)

print("\nCSV files found:", len(csv_files))

for filename in csv_files:
    print("\n" + "-" * 60)
    print("File:", filename)

    api.dataset_download_file(
        DATASET,
        file_name=filename,
        path=str(OUTPUT),
        force=False,
        quiet=True,
    )

    local_name = PurePosixPath(filename).name

    candidates = list(
        OUTPUT.rglob(local_name)
    ) + list(
        OUTPUT.rglob(local_name + ".zip")
    )

    if not candidates:
        print("Download completed, but file not located.")
        continue

    path = candidates[0]

    if path.suffix.lower() == ".zip":
        import zipfile

        with zipfile.ZipFile(path) as archive:
            csv_members = [
                name for name in archive.namelist()
                if name.lower().endswith(".csv")
            ]

            if not csv_members:
                print("No CSV inside archive.")
                continue

            with archive.open(csv_members[0]) as stream:
                df = pd.read_csv(stream)
    else:
        df = pd.read_csv(path)

    print("Rows:", len(df))
    print("Columns:", df.columns.tolist())
    print("\nFirst 3 rows:")
    print(df.head(3).to_string(index=False))

print("\nMetadata inspection complete.")
