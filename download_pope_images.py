import json
from pathlib import Path

import requests
import urllib3

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

ANNOTATION_DIR = Path("POPE/output/coco")
IMAGE_DIR = Path("data/coco_val2014")

FILES = [
    ANNOTATION_DIR / "coco_pope_random.json",
    ANNOTATION_DIR / "coco_pope_popular.json",
    ANNOTATION_DIR / "coco_pope_adversarial.json",
]


def read_jsonl(path):
    with path.open("r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def download_image(filename):
    destination = IMAGE_DIR / filename

    if destination.exists() and destination.stat().st_size > 0:
        return False

    url = f"https://images.cocodataset.org/val2014/{filename}"
    temporary = destination.with_suffix(destination.suffix + ".part")

    response = requests.get(
        url,
        timeout=60,
        verify=False,
    )
    response.raise_for_status()

    temporary.write_bytes(response.content)
    temporary.replace(destination)
    return True


def main():
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)

    images = set()

    for path in FILES:
        records = read_jsonl(path)
        print(f"{path.name}: {len(records)} questions")

        if len(records) != 3000:
            raise ValueError(
                f"Expected 3000 questions in {path}, got {len(records)}"
            )

        images.update(record["image"] for record in records)

    images = sorted(images)
    print(f"Unique POPE images: {len(images)}")

    for index, filename in enumerate(images, start=1):
        try:
            downloaded = download_image(filename)
            status = "downloaded" if downloaded else "cached"
            print(f"{index}/{len(images)} {status}: {filename}")
        except Exception as error:
            print(f"{index}/{len(images)} FAILED: {filename}: {error}")

    available = sum(
        (IMAGE_DIR / filename).exists()
        and (IMAGE_DIR / filename).stat().st_size > 0
        for filename in images
    )

    print(f"\nAvailable images: {available}/{len(images)}")

    if available != len(images):
        raise RuntimeError("Some POPE images are missing.")


if __name__ == "__main__":
    main()