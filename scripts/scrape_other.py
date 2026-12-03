"""Collect 'other' images (not one of the 10 landmarks) for an open-set class.

Usage: python scripts/scrape_other.py <out_dir> [per_query]
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
from scrape import ahash  # noqa: E402

import requests  # noqa: E402
from io import BytesIO  # noqa: E402
from ddgs import DDGS  # noqa: E402
from PIL import Image  # noqa: E402

QUERIES = [
    # everyday scenes a tourist may shoot
    "hotel lobby interior", "christmas tree hotel lobby", "restaurant interior", "office interior",
    "living room interior", "shopping mall interior", "people selfie street", "group of friends photo",
    "plate of food restaurant", "street with cars city", "Tashkent city street", "Tashkent metro station",
    "park trees bench", "mountains landscape", "bazaar market stalls", "car parking lot",
    # buildings that look similar but are not our landmarks
    "Blue Mosque Istanbul", "Taj Mahal", "Sheikh Zayed mosque", "Hazrati Imam complex Tashkent",
    "Khast Imam Tashkent", "Kukeldash madrasa Tashkent", "Shah Mosque Isfahan", "Tashkent TV tower",
    "modern glass building", "old european church", "apartment building facade", "brick wall texture",
]


def run(out_dir, per_query):
    os.makedirs(out_dir, exist_ok=True)
    seen, saved = set(), 0
    for qi, q in enumerate(QUERIES):
        try:
            results = list(DDGS().images(q, max_results=per_query * 2, safesearch="on", type_image="photo"))
        except Exception as e:
            print(f"search failed {q!r}: {type(e).__name__}", flush=True)
            time.sleep(5)
            continue
        got = 0
        for r in results:
            if got >= per_query:
                break
            try:
                img = Image.open(BytesIO(requests.get(r["image"], timeout=10, headers={"User-Agent": "Mozilla/5.0"}).content)).convert("RGB")
            except Exception:
                continue
            if min(img.size) < 200:
                continue
            h = ahash(img)
            if h in seen:
                continue
            seen.add(h)
            img.thumbnail((800, 800))
            img.save(os.path.join(out_dir, f"o{qi:02d}_{got:02d}.jpg"), "JPEG", quality=88)
            got += 1
            saved += 1
        print(f"{q}: {got}", flush=True)
        time.sleep(2)
    print("TOTAL", saved)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 14)
