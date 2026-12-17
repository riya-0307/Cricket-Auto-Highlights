"""Draws the BRD v3 figures: docs/img/pipeline_v3.png and docs/img/system_v3.png.
usage: python docs/make_diagrams.py"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path(__file__).parent / "img"
INK, MUTED, EDGE = "#1d2330", "#5b6475", "#9aa3b2"
FILL = {"io": "#f1f3f7", "model": "#e6f2ea", "ocr": "#fdf0e1", "rule": "#fbe7e7", "out": "#e4edfb"}


def box(ax, x, y, w, h, title, body="", kind="io", fs=10.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=FILL[kind], ec=EDGE, lw=1.2))
    if body:
        ax.text(x + w / 2, y + h - 0.32, title, ha="center", va="top", fontsize=fs, weight="bold", color=INK)
        ax.text(x + w / 2, y + h - 0.72, body, ha="center", va="top", fontsize=8.3, color=MUTED, linespacing=1.35)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=fs, weight="bold", color=INK)


def arrow(ax, p, q, label="", rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=13, lw=1.3, color="#7a8394",
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2))
    if label:
        ax.text((p[0] + q[0]) / 2 + 0.12, (p[1] + q[1]) / 2, label, fontsize=8, color=MUTED, va="center",
                style="italic")


def bus(ax, xs_from, y_from, y_bus, xs_to, y_to, label=""):
    c = "#7a8394"
    for x in xs_from:
        ax.plot([x, x], [y_from, y_bus], color=c, lw=1.3)
    ax.plot([min(xs_from + xs_to), max(xs_from + xs_to)], [y_bus, y_bus], color=c, lw=1.3)
    for x in xs_to:
        arrow(ax, (x, y_bus), (x, y_to))
    if label:
        ax.text(8, y_bus + 0.08, label, ha="center", va="bottom", fontsize=8, color=MUTED, style="italic",
                bbox=dict(fc="white", ec="none", pad=1))


def legend(ax, x, y):
    for i, (k, t) in enumerate([("model", "trained / pretrained model"), ("ocr", "text reading (OCR)"),
                                ("rule", "rules (no model)"), ("io", "video processing"), ("out", "output")]):
        ax.add_patch(FancyBboxPatch((x + i * 3.3, y), 0.35, 0.28, boxstyle="round,pad=0.01", fc=FILL[k], ec=EDGE))
        ax.text(x + i * 3.3 + 0.5, y + 0.14, t, fontsize=8.5, color=MUTED, va="center")


def pipeline():
    fig, ax = plt.subplots(figsize=(16, 12.5))
    ax.set_xlim(0, 16); ax.set_ylim(0, 12.5); ax.axis("off")
    box(ax, 4.5, 11.3, 7, 0.9, "Match video", "any length: 10-min clip to a full 4-5 h broadcast (.ts / .mp4 / .mkv)", "io")
    box(ax, 4.5, 9.85, 7, 1.0, "1. Decode (ffmpeg)", "frames 2 fps  ·  small frames 25 fps  ·  score-bar strip 1 fps  ·  audio", "io")
    arrow(ax, (8, 11.3), (8, 10.85))
    # shared analysis
    box(ax, 0.3, 7.6, 4.8, 1.75, "2a. Camera cuts", "TransNetV2 (pretrained)\nfinds every cut between camera shots\nso clips start and end on a cut", "model")
    box(ax, 5.6, 7.6, 4.8, 1.75, "2b. Picture features", "EfficientNet-B0 (fine-tuned on our\n12 camera-view labels)\none feature vector per half second", "model")
    box(ax, 10.9, 7.6, 4.8, 1.75, "2c. Text on screen", "EasyOCR on the Kaggle GPU\n(Apple Vision on a Mac)\nscore bar + full-frame graphics", "ocr")
    for x in (2.7, 8, 13.3):
        arrow(ax, (8, 9.85), (x, 9.35))
    # modes
    box(ax, 0.3, 4.6, 7.2, 2.4, "3a. Mode 1: score bar found",
        "Score-bar parser: every ball's runs, wickets, over,\nbatters and bowler, read from the broadcaster's own scoring\n\n"
        "Editorial rules (configs/round3.json): pick wickets, sixes,\nfours, fifties, near-misses, first and last ball; cut each clip\n"
        "from the bowler's run-up to the end of the reaction", "rule")
    box(ax, 8.5, 4.6, 7.2, 2.4, "3b. Mode 2: no score bar needed",
        "Delivery model (GRU): where does each ball start?\n"
        "Moment model (GRU): four / six / wicket / near-miss / dot\nfrom 42 s of pictures + on-screen graphics\n"
        "Wicket rules: long gap before the next ball (new batter);\n'IPL CAREER' new-batter card", "model")
    bus(ax, [2.7, 8, 13.3], 7.6, 7.3, [3.9, 12.1], 7.0, "all three feed both modes")
    # shot analysis
    box(ax, 0.3, 2.2, 7.2, 1.75, "4a. Batting shot type",
        "Faster R-CNN finds the batter  →  RTMPose-l body keypoints\n→  GCN-TCN pose model: drive, cut, pull, sweep,\nflick, defence", "model")
    box(ax, 8.5, 2.2, 7.2, 1.75, "4b. Pace or spin",
        "DINOv2-small picture features of the delivery\n→  BiGRU: pace or spin", "model")
    bus(ax, [3.9, 12.1], 4.6, 4.3, [3.9, 12.1], 3.95, "clips from either mode")
    # output
    box(ax, 2.5, 0.45, 11, 1.25, "5. Captions + render (ffmpeg)  →  outputs",
        "two highlight reels (Mode 1, Mode 2) with captions 'Four | Drive | pace | 1.1 GT 9-0'  ·  per-clip CSVs  ·  match stats  ·  web app", "out")
    arrow(ax, (3.9, 2.2), (6, 1.7)); arrow(ax, (12.1, 2.2), (10, 1.7))
    legend(ax, 0.3, 0.02)
    fig.savefig(OUT / "pipeline_v3.png", dpi=130, bbox_inches="tight", facecolor="white")


def system():
    fig, ax = plt.subplots(figsize=(16, 6))
    ax.set_xlim(0, 16); ax.set_ylim(-0.7, 5.2); ax.axis("off")
    box(ax, 0.2, 1.7, 3.0, 1.8, "User's browser", "upload a video\nwatch reels, clips\nand stats", "io")
    box(ax, 4.2, 1.7, 3.6, 1.8, "Web server (Mac)", "webapp/server.py\nqueues jobs, uploads,\ndownloads results", "io")
    box(ax, 8.8, 3.0, 3.2, 1.6, "Kaggle dataset", "highlight-uploads\n(private, the video)", "io")
    box(ax, 8.8, 0.5, 3.2, 1.6, "Kaggle dataset", "highlight-app\n(code + models, 40 MB)", "io")
    box(ax, 12.9, 1.7, 2.9, 1.8, "Kaggle GPU job", "2 × Tesla T4\nfull_kaggle.py\nwhole pipeline", "model")
    arrow(ax, (3.2, 2.6), (4.2, 2.6), ""); arrow(ax, (4.2, 2.3), (3.2, 2.3))
    arrow(ax, (7.8, 2.9), (8.8, 3.7), "upload")
    arrow(ax, (12.0, 3.7), (12.9, 3.0)); arrow(ax, (12.0, 1.3), (12.9, 2.2))
    arrow(ax, (14.35, 1.7), (6.0, 1.7), rad=-0.42)
    ax.text(10.4, -0.45, "reels, clips and CSVs downloaded back", ha="center", fontsize=8.5, color=MUTED, style="italic")
    fig.savefig(OUT / "system_v3.png", dpi=130, bbox_inches="tight", facecolor="white")


pipeline(); system()
