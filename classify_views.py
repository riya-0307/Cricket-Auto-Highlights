"""Run a trained view classifier over the match frames (2 fps) -> views_<arch>.csv (t, label, conf, probs)"""
import sys, torch, timm, numpy as np, pandas as pd, time
from pathlib import Path
from PIL import Image
from torchvision import transforms as T
ck = torch.load(sys.argv[1], map_location="cpu"); fdir = Path(sys.argv[2]); out = sys.argv[3]
dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"   # Kaggle GPU / Mac
m = timm.create_model(ck["arch"], num_classes=len(ck["classes"])); m.load_state_dict(ck["state"]); m.eval().to(dev)
norm = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
def prep(p):
    x = T.functional.to_tensor(Image.open(p).convert("RGB").resize((256, 144))); x[:, int(144 * .88):, :] = 0; return norm(x)
files = sorted(fdir.glob("*.jpg")); P = []; t0 = time.time()
with torch.no_grad():
    for i in range(0, len(files), 256):
        x = torch.stack([prep(p) for p in files[i:i + 256]]).to(dev)
        P.append(m(x).softmax(1).cpu().numpy())
P = np.concatenate(P); C = ck["classes"]
df = pd.DataFrame(P, columns=C); df.insert(0, "t", [(int(p.stem) - 1) * 0.5 for p in files])
df.insert(1, "label", [C[i] for i in P.argmax(1)]); df.insert(2, "conf", P.max(1))
df.to_csv(out, index=False, float_format="%.3f"); print(len(files), "frames", f"{time.time()-t0:.0f}s"); print(df.label.value_counts().to_string())
