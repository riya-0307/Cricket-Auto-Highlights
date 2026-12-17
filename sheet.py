"""Contact sheet of the match between two times (1 frame per `step` s), green tag = score bar visible."""
import sys, pandas as pd
from PIL import Image, ImageDraw
w, a, b, out = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]; step = float(sys.argv[5]) if len(sys.argv) > 5 else 1
st = pd.read_csv(f"{w}/scorebar_state.csv").set_index("sec"); vw = pd.read_csv(f"{w}/views.csv").set_index("t")
ts = [a + k * step for k in range(int((b - a) / step))]; cols = 10
W = Image.new("RGB", (192 * cols, 108 * ((len(ts) + cols - 1) // cols)), "black"); d = ImageDraw.Draw(W)
for k, t in enumerate(ts):
    x, y = (k % cols) * 192, (k // cols) * 108
    W.paste(Image.open(f"{w}/frames/{int(round(2 * t)) + 1:06d}.jpg").resize((192, 108)), (x, y))
    lv = bool(st.live.get(int(t), False)); lab = vw.label.get(round(t * 2) / 2, "")
    d.rectangle([x, y, x + 150, y + 13], fill=(0, 120, 0) if lv else (150, 0, 0)); d.text((x + 2, y + 1), f"{t:.0f} {lab[:14]}", fill="white")
W.save(out)
