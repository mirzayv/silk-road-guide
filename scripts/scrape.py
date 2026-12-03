"""Download landmark photos with DuckDuckGo image search.

Usage: python scripts/scrape.py <out_dir> [per_query]
Images are validated with Pillow, resized so the long side is <= 800px,
and de-duplicated by an average hash.
"""
import hashlib
import os
import sys
import time
from io import BytesIO

import requests
from ddgs import DDGS
from PIL import Image

LANDMARKS = {
    "registan": ["Registan Samarkand", "Registan square madrasas", "Registan Samarkand night", "Ulugbek madrasa Registan"],
    "shah_i_zinda": ["Shah-i-Zinda Samarkand", "Shahi Zinda necropolis street", "Shah-i-Zinda mausoleums tiles"],
    "gur_e_amir": ["Gur-e-Amir mausoleum Samarkand", "Gur Emir Samarkand dome", "Amir Timur mausoleum Samarkand"],
    "bibi_khanym": ["Bibi-Khanym mosque Samarkand", "Bibi Khanum mosque", "Bibi-Khanym mosque portal"],
    "ark_bukhara": ["Ark fortress Bukhara", "Ark of Bukhara walls", "Ark citadel Bukhara gate"],
    "kalyan_minaret": ["Kalyan minaret Bukhara", "Poi Kalyan Bukhara", "Kalon minaret Bukhara"],
    "lyabi_hauz": ["Lyabi-Hauz Bukhara", "Lyab-i Hauz pond Bukhara", "Nadir Divan-Begi madrasa Bukhara"],
    "samanid": ["Samanid mausoleum Bukhara", "Ismail Samani mausoleum", "Samanid mausoleum brick"],
    "kalta_minor": ["Kalta Minor Khiva", "Kalta Minor minaret Khiva", "Kalta Minor blue minaret"],
    "islam_khoja": ["Islam Khoja minaret Khiva", "Islam Khodja minaret", "Islam Khoja minaret Itchan Kala"],
}


def ahash(img):
    small = img.convert("L").resize((16, 16))
    px = list(small.getdata())
    avg = sum(px) / len(px)
    return hashlib.md5(bytes(int(p > avg) for p in px)).hexdigest()


def run(out_dir, per_query):
    for name, queries in LANDMARKS.items():
        target = os.path.join(out_dir, name)
        os.makedirs(target, exist_ok=True)
        seen = set()
        saved = 0
        for qi, q in enumerate(queries):
            try:
                results = list(DDGS().images(q, max_results=per_query * 2, safesearch="on", type_image="photo"))
            except Exception as e:
                print(f"  search failed {q!r}: {type(e).__name__}", flush=True)
                time.sleep(5)
                continue
            got = 0
            for r in results:
                if got >= per_query:
                    break
                try:
                    resp = requests.get(r["image"], timeout=10, headers={"User-Agent": "Mozilla/5.0"})
                    img = Image.open(BytesIO(resp.content)).convert("RGB")
                except Exception:
                    continue
                if min(img.size) < 200:
                    continue
                h = ahash(img)
                if h in seen:
                    continue
                seen.add(h)
                img.thumbnail((800, 800))
                img.save(os.path.join(target, f"q{qi}_{got:03d}.jpg"), "JPEG", quality=88)
                got += 1
                saved += 1
            time.sleep(2)
        print(f"{name}: {saved} images", flush=True)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 50)
