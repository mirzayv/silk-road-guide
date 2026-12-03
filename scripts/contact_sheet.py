"""Make one numbered contact sheet per class so bad images can be spotted.

Usage: python scripts/contact_sheet.py <data_dir> <out_dir>
"""
import os
import sys

from PIL import Image, ImageDraw

data_dir, out_dir = sys.argv[1], sys.argv[2]
os.makedirs(out_dir, exist_ok=True)
T, COLS = 128, 12
for cls in sorted(os.listdir(data_dir)):
    d = os.path.join(data_dir, cls)
    if not os.path.isdir(d):
        continue
    files = sorted(f for f in os.listdir(d) if f.endswith(".jpg"))
    rows = (len(files) + COLS - 1) // COLS
    sheet = Image.new("RGB", (COLS * T, max(rows, 1) * T), "white")
    draw = ImageDraw.Draw(sheet)
    for i, f in enumerate(files):
        im = Image.open(os.path.join(d, f)).convert("RGB")
        im.thumbnail((T, T))
        x, y = (i % COLS) * T, (i // COLS) * T
        sheet.paste(im, (x, y))
        draw.rectangle([x, y, x + 34, y + 14], fill="black")
        draw.text((x + 2, y + 1), str(i), fill="yellow")
    sheet.save(os.path.join(out_dir, f"{cls}.jpg"), quality=80)
    with open(os.path.join(out_dir, f"{cls}.txt"), "w") as fh:
        fh.write("\n".join(files))
    print(cls, len(files))
