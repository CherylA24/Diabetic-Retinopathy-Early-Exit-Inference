"""
Live demo: confidence-calibrated early exit for 5-class DR grading.

Run from the project folder (the one that contains runs/):
    pip install gradio
    python demo_app.py
A page opens in your browser (http://127.0.0.1:7860). Everything runs locally on the CPU.

What it shows for one fundus image:
  * the predicted ICDR grade and the confidence at the exit head
  * the path taken: exited early, or continued through the full network
  * CPU time of the early-exit model vs the same backbone without exit, and the MACs used
"""

import os
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models
from torchvision import transforms as T
from torch.utils.flop_counter import FlopCounterMode
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")   # works offline, no telemetry
import gradio as gr

# ----------------------------------------------------------------------------- settings
RES = 512
N_THREADS = 4            # CPU threads, same as the latency experiments
N_TIMING = 5             # each timing = median of this many runs
SAMPLES_DIR = Path("runs/figures/samples")   # example images shown under the upload box
NUM_THRESH = 4
GRADES = ["0 · No DR", "1 · Mild NPDR", "2 · Moderate NPDR", "3 · Severe NPDR", "4 · Proliferative DR"]

# Values from the experiments (validation-selected). Change here if your outputs differ.
MODELS = {
    "E4 · MobileNetV3-L + exit + KD (cheapest)": dict(
        backbone="mobilenet_v3_large", exit_after=10, ckpt="runs/e4/best.pt",
        static_ckpt="runs/e1/best.pt", T=1.269, tau=0.87),
    "E6 · EfficientNet-B0 + exit + ensemble KD (most accurate)": dict(
        backbone="efficientnet_b0", exit_after=4, ckpt="runs/e6_effb0_joint_ensKD/best.pt",
        static_ckpt="runs/bl_efficientnet_b0/best.pt", T=1.199, tau=0.98),
}

torch.set_num_threads(N_THREADS)
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
TF = T.Compose([T.Resize((RES, RES)), T.ToTensor(), T.Normalize(MEAN, STD)])   # same as validation in training


# ----------------------------------------------------------------------------- models
def build_backbone(name):
    """Same architecture as in training: torchvision backbone with a 4-output ordinal head."""
    if name == "mobilenet_v3_large":
        m = models.mobilenet_v3_large(weights=None)
    elif name == "efficientnet_b0":
        m = models.efficientnet_b0(weights=None)
    else:
        raise ValueError(name)
    m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, NUM_THRESH)
    return m


class EarlyExitNet(nn.Module):
    """Backbone split after features[k]: trunk -> exit head, or trunk -> rest -> final head."""

    def __init__(self, base, exit_after, width=128):
        super().__init__()
        self.trunk = base.features[: exit_after + 1]
        self.rest = base.features[exit_after + 1:]
        self.pool = base.avgpool
        self.classifier = base.classifier
        c = [m for m in self.trunk.modules() if isinstance(m, nn.Conv2d)][-1].out_channels
        self.exit_head = nn.Sequential(
            nn.Conv2d(c, width, 1, bias=False), nn.BatchNorm2d(width), nn.Hardswish(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.2), nn.Linear(width, NUM_THRESH))

    def final_from_features(self, h):
        return self.classifier(self.pool(self.rest(h)).flatten(1))


def load(model, path):
    try:
        model.load_state_dict(torch.load(path, map_location="cpu"))
    except FileNotFoundError:
        raise SystemExit(f"Checkpoint not found: {path}  (run this script from the project folder)")
    except RuntimeError as e:
        raise SystemExit(f"Checkpoint {path} does not match the architecture:\n{e}")
    return model.float().eval()


def grade_probs(logits, T_=1.0):
    """4 cumulative logits -> 5 grade probabilities (order enforced with a cumulative minimum)."""
    s = torch.sigmoid(logits.float() / T_)
    s = torch.cummin(s, dim=1).values
    s = torch.cat([torch.ones_like(s[:, :1]), s, torch.zeros_like(s[:, :1])], 1)
    return (s[:, :-1] - s[:, 1:]).clamp_min(0)[0].numpy()


def macs(fn, x):
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        fn(x)
    return fc.get_total_flops() / 2 / 1e9


print("Loading models ...")
LOADED = {}
x0 = torch.randn(1, 3, RES, RES)
for name, cfg in MODELS.items():
    ee = load(EarlyExitNet(build_backbone(cfg["backbone"]), cfg["exit_after"]), cfg["ckpt"])
    static = load(build_backbone(cfg["backbone"]), cfg["static_ckpt"])
    gm_exit = macs(lambda z: ee.exit_head(ee.trunk(z)), x0)
    gm_full = macs(lambda z: (ee.exit_head(h := ee.trunk(z)), ee.final_from_features(h)), x0)
    gm_static = macs(static, x0)
    with torch.no_grad():                      # warm-up so the first demo image is not slow
        for _ in range(3):
            ee.final_from_features(ee.trunk(x0)); static(x0)
    LOADED[name] = dict(cfg, ee=ee, static=static, gm_exit=gm_exit, gm_full=gm_full, gm_static=gm_static)
    print(f"  {name}: exit path {gm_exit:.2f} GMAC | continue path {gm_full:.2f} | static {gm_static:.2f}")


# ----------------------------------------------------------------------------- preprocessing
def autocrop(img, thr=10):
    """Optional, for raw photos: crop the black border around the retina and pad to a square."""
    a = np.asarray(img.convert("L"))
    ys, xs = np.where(a > thr)
    if len(xs) == 0:
        return img
    img = img.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    w, h = img.size; side = max(w, h)
    sq = Image.new("RGB", (side, side), (0, 0, 0))
    sq.paste(img, ((side - w) // 2, (side - h) // 2))
    return sq


def timed(fn, n=N_TIMING):
    ts, out = [], None
    with torch.no_grad():
        for _ in range(n):
            t0 = time.perf_counter(); out = fn(); ts.append(time.perf_counter() - t0)
    return out, 1000 * float(np.median(ts))


# ----------------------------------------------------------------------------- inference
def run(image_path, model_name, crop):
    if image_path is None:
        return "Upload or pick an image first.", None, ""
    m = LOADED[model_name]
    img = Image.open(image_path).convert("RGB")
    if crop:
        img = autocrop(img)
    x = TF(img)[None]

    def adaptive():
        """Exactly what the screening device runs: stop early if the exit is confident about grade 0."""
        h = m["ee"].trunk(x)
        p_exit = grade_probs(m["ee"].exit_head(h), m["T"])
        if p_exit.max() >= m["tau"] and p_exit.argmax() == 0:
            return True, p_exit, None
        return False, p_exit, m["ee"].final_from_features(h)

    (exited, p_exit, final_logits), t_ee = timed(adaptive)
    static_logits, t_static = timed(lambda: m["static"](x))

    if exited:
        grade, probs = 0, p_exit
        path = f"**Exited early** after the first part of the network ({m['gm_exit']:.2f} GMAC)"
    else:
        grade = int((torch.sigmoid(final_logits) > 0.5).sum())
        probs = grade_probs(final_logits)
        path = f"**Continued to the full network** ({m['gm_full']:.2f} GMAC)"
    static_grade = int((torch.sigmoid(static_logits) > 0.5).sum())

    label = re.search(r"grade(\d)", Path(image_path).name)
    label_txt = f"\n\nDataset label (from file name): **{GRADES[int(label.group(1))]}**" if label else ""
    referable = "Refer to an eye doctor" if grade >= 2 else "No referral needed"
    summary = (f"## {GRADES[grade]}\n{referable}{label_txt}\n\n"
               f"{path}\n\n"
               f"Exit-head confidence: **{p_exit.max():.3f}** for grade {int(p_exit.argmax())} "
               f"(threshold τ = {m['tau']:.2f}; only a confident grade 0 may exit)")

    speed = 1 - t_ee / t_static
    gm_used = m["gm_exit"] if exited else m["gm_full"]
    latency = ("| | Early-exit model | Same backbone, no exit |\n|---|---|---|\n"
               f"| CPU time (median of {N_TIMING}) | **{t_ee:.1f} ms** | {t_static:.1f} ms |\n"
               f"| Computation | {gm_used:.2f} GMAC | {m['gm_static']:.2f} GMAC |\n"
               f"| Prediction | {GRADES[grade]} | {GRADES[static_grade]} |\n\n"
               f"Early exit was **{abs(speed):.0%} {'faster' if speed >= 0 else 'slower'}** on this image.")
    return summary, {g: float(p) for g, p in zip(GRADES, probs)}, latency


# ----------------------------------------------------------------------------- page
examples = sorted(str(p) for p in SAMPLES_DIR.glob("*.jpg")) if SAMPLES_DIR.exists() else []

with gr.Blocks(title="Early-exit DR grading demo") as demo:
    gr.Markdown("# Confidence-calibrated early exit for DR grading\n"
                "Upload a fundus photo. Easy, clearly normal images stop early; everything else uses the full network. "
                "Runs on this laptop's CPU. *Research demo, not a medical device.*")
    with gr.Row():
        with gr.Column(scale=1):
            inp = gr.Image(type="filepath", label="Fundus image", height=360)
            model_sel = gr.Radio(list(MODELS), value=list(MODELS)[0], label="Model")
            crop = gr.Checkbox(value=False, label="Auto-crop black border (only for raw photos, not for the cached dataset images)")
            btn = gr.Button("Grade image", variant="primary")
            if examples:
                gr.Examples(examples=examples, inputs=inp, label="Example images")
        with gr.Column(scale=1):
            out_summary = gr.Markdown()
            out_probs = gr.Label(num_top_classes=5, label="Grade probabilities")
            out_latency = gr.Markdown()
    btn.click(run, [inp, model_sel, crop], [out_summary, out_probs, out_latency])

if __name__ == "__main__":
    demo.launch()