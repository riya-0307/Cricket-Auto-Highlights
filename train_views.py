"""Fine-tune an ImageNet CNN (timm) as the broadcast view classifier.
usage: python train_views.py efficientnet_b0|mobilenetv3_large_100 [epochs]
Data: work/viewset/{train,val}/<label>/*.jpg (build_viewset.py). Score-bar band (bottom 12%) is masked
so the model cannot shortcut on the graphic. Writes models/<arch>.pt + reports/views_<arch>.json"""
import sys, json, time, torch, timm, numpy as np
from pathlib import Path
from torch import nn
from torchvision import datasets, transforms as T
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
H = Path(__file__).resolve().parent
arch = sys.argv[1]; EPOCHS = int(sys.argv[2]) if len(sys.argv) > 2 else 6
dev = "mps" if torch.backends.mps.is_available() else "cpu"
class Mask:
    def __call__(self, x): x = x.clone(); x[:, int(x.shape[1] * .88):, :] = 0; return x
norm = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
tr = T.Compose([T.Resize((144, 256)), T.RandomResizedCrop((144, 256), scale=(0.7, 1), ratio=(1.6, 1.95)),
                T.RandomHorizontalFlip(), T.ColorJitter(.3, .3, .3, .03), T.ToTensor(), Mask(), norm])
te = T.Compose([T.Resize((144, 256)), T.ToTensor(), Mask(), norm])
dtr = datasets.ImageFolder(H / "work/viewset/train", tr); dva = datasets.ImageFolder(H / "work/viewset/val", te, allow_empty=True)
assert dtr.classes == dva.classes, (dtr.classes, dva.classes)
C = dtr.classes; cnt = np.bincount(dtr.targets, minlength=len(C))
w = torch.tensor((cnt.sum() / np.maximum(cnt, 1)) ** 0.5, dtype=torch.float32); w /= w.mean()
sw = (1.0 / np.maximum(cnt, 1)) ** 0.5
sampler = torch.utils.data.WeightedRandomSampler(sw[dtr.targets], len(dtr), replacement=True)
ltr = torch.utils.data.DataLoader(dtr, 64, sampler=sampler, num_workers=0)
lva = torch.utils.data.DataLoader(dva, 128, num_workers=0)
m = timm.create_model(arch, pretrained=True, num_classes=len(C), drop_rate=0.2).to(dev)
opt = torch.optim.AdamW(m.parameters(), lr=1e-3 if "mobilenet" in arch else 6e-4, weight_decay=0.02)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=opt.param_groups[0]["lr"], total_steps=EPOCHS * len(ltr), pct_start=0.15)
lossf = nn.CrossEntropyLoss(label_smoothing=0.1)
def evaluate():
    m.eval(); P, Y = [], []
    with torch.no_grad():
        for x, y in lva: P.append(m(x.to(dev)).softmax(1).cpu()); Y.append(y)
    P = torch.cat(P).numpy(); Y = torch.cat(Y).numpy(); return P, Y
best, hist = -1, []
for ep in range(EPOCHS):
    m.train(); t0 = time.time(); L = 0
    for x, y in ltr:
        x, y = x.to(dev), y.to(dev); loss = lossf(m(x), y)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step(); L += loss.item()
    P, Y = evaluate(); yp = P.argmax(1)
    acc, f1 = accuracy_score(Y, yp), f1_score(Y, yp, average="macro")
    hist.append(dict(epoch=ep, loss=L / len(ltr), val_acc=acc, val_macro_f1=f1, sec=time.time() - t0))
    print(hist[-1], flush=True)
    if f1 > best: best = f1; torch.save({"arch": arch, "classes": C, "state": m.state_dict()}, H / f"models/{arch}.pt")
# timing (latency per frame, batch 1 CPU and batch 64 on device)
ck = torch.load(H / f"models/{arch}.pt"); m.load_state_dict(ck["state"]); P, Y = evaluate(); yp = P.argmax(1)
m.eval(); x = torch.randn(64, 3, 144, 256, device=dev)
with torch.no_grad():
    for _ in range(3): m(x)
    t0 = time.time(); [m(x) for _ in range(10)]; torch.mps.synchronize() if dev == "mps" else None
    thr = 640 / (time.time() - t0)
mc = timm.create_model(arch, num_classes=len(C)).eval(); x1 = torch.randn(1, 3, 144, 256)
with torch.no_grad():
    for _ in range(3): mc(x1)
    t0 = time.time(); [mc(x1) for _ in range(20)]; lat = (time.time() - t0) / 20 * 1000
rep = dict(arch=arch, classes=C, params_m=sum(p.numel() for p in m.parameters()) / 1e6, history=hist,
           val_acc=accuracy_score(Y, yp), val_macro_f1=f1_score(Y, yp, average="macro"),
           per_class_f1=dict(zip(C, f1_score(Y, yp, average=None, labels=range(len(C))).round(3).tolist())),
           confusion=confusion_matrix(Y, yp, labels=range(len(C))).tolist(),
           throughput_fps_device=thr, latency_ms_cpu_b1=lat, n_train=len(dtr), n_val=len(dva))
json.dump(rep, open(H / f"reports/views_{arch}.json", "w"), indent=1); print(json.dumps({k: rep[k] for k in ["val_acc", "val_macro_f1", "params_m", "throughput_fps_device", "latency_ms_cpu_b1"]}))
