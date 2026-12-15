import json, glob
import numpy as np
from PIL import Image, ImageDraw
rows = [json.loads(l) for f in sorted(glob.glob("outputs/solv/scan_*.jsonl")) for l in open(f)]
XS = np.round(np.arange(0.09, 0.331, 0.03), 3); YS = np.round(np.arange(-0.15, 0.151, 0.03), 3)
grid = {}
for r in rows:
    grid.setdefault((round(r["x"], 3), round(r["y"], 3)), []).append(r["ok"])
print(f"{len(rows)} Laeufe, {sum(r['ok'] for r in rows)} geloest ({100*sum(r['ok'] for r in rows)/max(1,len(rows)):.0f} %)")
print("Zeilen: x (cm, nah am Roboter oben), Spalten: y (cm).  Zahl = geloeste Laeufe von 2, '.' = noch nicht gelaufen")
print("      " + " ".join(f"{y*100:+4.0f}" for y in YS))
for x in XS:
    line = []
    for y in YS:
        v = grid.get((round(float(x), 3), round(float(y), 3)))
        line.append("   ." if v is None else f"{sum(v):>3d}/{len(v)}"[-4:])
    print(f"x={x*100:3.0f} " + " ".join(line))
S = 56; im = Image.new("RGB", (len(YS) * S + 90, len(XS) * S + 50), "white"); d = ImageDraw.Draw(im)
for a, x in enumerate(XS):
    d.text((8, 50 + a * S + S // 2 - 5), f"x={x*100:.0f}", fill="black")
    for b, y in enumerate(YS):
        v = grid.get((round(float(x), 3), round(float(y), 3)))
        col = (200, 200, 200) if v is None else (int(220 - 160 * sum(v) / len(v)), int(60 + 150 * sum(v) / len(v)), 80)
        d.rectangle([80 + b * S, 40 + a * S, 80 + (b + 1) * S - 2, 40 + (a + 1) * S - 2], fill=col)
        if v: d.text((80 + b * S + 18, 40 + a * S + 20), f"{sum(v)}/{len(v)}", fill="white")
for b, y in enumerate(YS): d.text((80 + b * S + 14, 22), f"{y*100:+.0f}", fill="black")
d.text((80, 6), "y (cm) ->    gruen = Experte loest, rot = nicht", fill="black")
im.save("outputs/solv/map.png"); print("Karte: outputs/solv/map.png")
