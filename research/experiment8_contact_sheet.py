
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

AUDIT_DIR = Path("research/experiment8_audit")
OUTPUT_DIR = AUDIT_DIR / "contact_sheets"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = (180, 180)
COLUMNS = 5
ROWS = 3
LABEL_HEIGHT = 48


def create_sheet(csv_name, output_name, title):
    df = pd.read_csv(AUDIT_DIR / csv_name)

    if df.empty:
        print(f"No images in {csv_name}")
        return

    df = df.head(COLUMNS * ROWS)

    sheet = Image.new(
        "RGB",
        (
            COLUMNS * IMAGE_SIZE[0],
            ROWS * (IMAGE_SIZE[1] + LABEL_HEIGHT),
        ),
        "white",
    )

    draw = ImageDraw.Draw(sheet)

    for index, row in enumerate(df.itertuples(index=False)):
        path = Path(row.image_path)

        if not path.is_file():
            print("Missing:", path)
            continue

        with Image.open(path) as source:
            image = source.convert("RGB")
            image.thumbnail(IMAGE_SIZE)

        col = index % COLUMNS
        row_index = index // COLUMNS

        x = col * IMAGE_SIZE[0]
        y = row_index * (IMAGE_SIZE[1] + LABEL_HEIGHT)

        sheet.paste(image, (x, y))

        draw.text(
            (x + 5, y + IMAGE_SIZE[1] + 5),
            f"P(fake): {row.fake_probability:.3f}",
            fill="black",
        )

        draw.text(
            (x + 5, y + IMAGE_SIZE[1] + 24),
            str(row.category),
            fill="black",
        )

    output_path = OUTPUT_DIR / output_name
    sheet.save(output_path)

    print(f"{title}: {output_path}")


create_sheet(
    "real_as_fake.csv",
    "real_as_fake.jpg",
    "Genuine faces misclassified as fake",
)

create_sheet(
    "fake_as_real.csv",
    "fake_as_real.jpg",
    "Manipulated faces misclassified as real",
)
