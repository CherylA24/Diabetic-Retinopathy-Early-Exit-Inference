# %% [markdown]
# ## Figures for documentation (computed from the saved runs, not typed-in numbers)
# Run after the E1 definition cells (needs tr, va, te, metrics, decode_logits, sigmoid).
# Every figure is saved to runs/figures/.

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

FIG_DIR = Path("runs/figures"); FIG_DIR.mkdir(parents=True, exist_ok=True)
NAVY, BLUE, GREY, RED, GREEN = "#044D83", "#1A77A8", "#9AABBA", "#B5483A", "#2E8B6E"
GRADES = ["Grade 0", "Grade 1", "Grade 2", "Grade 3", "Grade 4"]


def bar_labels(ax, bars, fmt="{:.3f}", pad=3, fontsize=9):
    """Write the value above every bar."""
    for b in bars:
        h = b.get_height()
        ax.annotate(fmt.format(h), (b.get_x() + b.get_width() / 2, h), xytext=(0, pad),
                    textcoords="offset points", ha="center", va="bottom", fontsize=fontsize)


def grouped_bars(ax, groups, series, colors, fmt="{:.3f}", width=0.8):
    """groups: x labels; series: {name: list of values (one per group)}."""
    n = len(series); w = width / n; x = np.arange(len(groups))
    for i, ((name, vals), c) in enumerate(zip(series.items(), colors)):
        bars = ax.bar(x - width / 2 + w * (i + 0.5), vals, w, label=name, color=c)
        bar_labels(ax, bars, fmt)
    ax.set_xticks(x); ax.set_xticklabels(groups)

# %% [markdown]
# ### Figure 1: patient-level split and class balance

# %%
pkey = lambda d: (d["dataset"].astype(str) + "::" + d["patient"].astype(str))
p_tr, p_va, p_te = set(pkey(tr)), set(pkey(va)), set(pkey(te))
print("Patients shared train/val:", len(p_tr & p_va), "| train/test:", len(p_tr & p_te),
      "| val/test:", len(p_va & p_te), "(all must be 0)")

fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1, 1.4]})

# (a) images per split, stacked by dataset, with patient counts
ax = axes[0]
splits = {"Train": tr, "Validation": va, "Test": te}
bottom = np.zeros(3)
for ds, c in [("BRSET", NAVY), ("mBRSET", RED)]:
    vals = np.array([(d["dataset"] == ds).sum() for d in splits.values()])
    ax.bar(list(splits), vals, bottom=bottom, color=c, label=ds, width=0.6)
    for i, v in enumerate(vals):
        ax.text(i, bottom[i] + v / 2, f"{v:,}", ha="center", va="center", color="white", fontsize=10)
    bottom += vals
for i, (name, d) in enumerate(splits.items()):
    ax.text(i, bottom[i], f"{len(d):,} images\n{pkey(d).nunique():,} patients",
            ha="center", va="bottom", fontsize=10)
ax.set_ylim(0, bottom.max() * 1.3); ax.set_ylabel("Images")
ax.set_title("(a) Patient-level split: no patient in two splits")
ax.legend(frameon=False, ncol=2, loc="upper center")

# (b) grade share: original training set vs what the sampler draws per epoch
ax = axes[1]
counts = np.bincount(tr["label"].to_numpy(), minlength=5).astype(float)
orig = counts / counts.sum() * 100
w_per_class = counts * counts ** -0.5          # n_k images, each drawn with weight n_k^-0.5 (power 0.5)
sampled = w_per_class / w_per_class.sum() * 100
grouped_bars(ax, GRADES, {"Original training set": orig,
                          "Per epoch, sqrt-inverse-frequency sampling": sampled},
             [GREY, NAVY], fmt="{:.1f}")
for i, n in enumerate(counts):
    ax.text(i, -9, f"n = {int(n):,}", ha="center", fontsize=9, color="#555555")
ax.set_ylim(-12, 100); ax.set_ylabel("Share of training images (%)")
ax.set_title("(b) Class balance in training"); ax.legend(frameon=False)
plt.tight_layout(); plt.savefig(FIG_DIR / "fig1_split_and_balance.png", dpi=200, bbox_inches="tight"); plt.show()

# %% [markdown]
# ### Figure 2: E0 leakage diagnostic

# %%
e0_split = pd.read_csv("runs/e0_image_split/e0_split_test.csv")
e0_pred = decode_logits(np.load("runs/e0_image_split/test_logits.npy"))
y0 = e0_split["label"].to_numpy(); leaked = e0_split["leaked"].to_numpy().astype(bool)
e1_pred = decode_logits(np.load("runs/e1/test_logits.npy")); y1 = te["label"].to_numpy()

subsets = {"E1, patient split": (y1, e1_pred),
           "E0, all test": (y0, e0_pred),
           f"E0, leaked patients\n(n = {leaked.sum():,})": (y0[leaked], e0_pred[leaked]),
           f"E0, unseen patients\n(n = {(~leaked).sum():,})": (y0[~leaked], e0_pred[~leaked])}
subsets = {k: v for k, v in subsets.items() if len(v[0])}
ms = {k: metrics(y, p) for k, (y, p) in subsets.items()}

fig, ax = plt.subplots(figsize=(11, 5))
grouped_bars(ax, list(ms), {"QWK": [m["qwk"] for m in ms.values()],
                            "Macro-F1": [m["macro_f1"] for m in ms.values()],
                            "Referable sensitivity": [m["sens_ref"] for m in ms.values()]},
             [NAVY, BLUE, GREY])
ax.set_ylim(0, 1.05); ax.set_ylabel("Test score")
ax.set_title(f"E0 leakage diagnostic: {leaked.mean():.1%} of E0 test images have their patient in train")
ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.15))
plt.tight_layout(); plt.savefig(FIG_DIR / "fig2_e0_leakage.png", dpi=200, bbox_inches="tight"); plt.show()

# %% [markdown]
# ### Figure 3: how often the exit triggers, per camera (test set)

# %%
ee_runs = {"E3a frozen": "runs/e3", "E3b joint": "runs/e3b_joint",
           "E4 joint + KD": "runs/e4", "E5 EfficientNet-B0": "runs/e5_effb0_joint"}
rates = {"BRSET (tabletop)": [], "mBRSET (handheld)": []}
names = []
for name, path in ee_runs.items():
    f = Path(path) / "test_predictions_grade0_only.csv"
    if not f.exists():
        print("missing:", f); continue
    d = pd.read_csv(f); names.append(name)
    rates["BRSET (tabletop)"].append(d.loc[d.dataset == "BRSET", "exited"].mean() * 100)
    rates["mBRSET (handheld)"].append(d.loc[d.dataset == "mBRSET", "exited"].mean() * 100)

fig, ax = plt.subplots(figsize=(10, 5))
grouped_bars(ax, names, rates, [NAVY, RED], fmt="{:.1f}", width=0.7)
ax.set_ylim(0, 105); ax.set_ylabel("Test images that exit early (%)")
ax.set_title("The exit rarely triggers on handheld images")
ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.1))
plt.tight_layout(); plt.savefig(FIG_DIR / "fig3_exit_rate_by_camera.png", dpi=200, bbox_inches="tight"); plt.show()

# %% [markdown]
# ### Figure 4: effect of knowledge distillation (test set)

# %%
kd_runs = {"E1 MobileNetV3-L": "runs/e1", "E2 = E1 + KD": "runs/e2", "Teacher ConvNeXt-T": "runs/teacher_convnext_t"}
km = {n: metrics(y1, decode_logits(np.load(Path(p) / "test_logits.npy"))) for n, p in kd_runs.items()}
cols = {"QWK": "qwk", "Macro-F1": "macro_f1", "Grade 1 recall": "recall_1", "Any-DR sensitivity": "sens_any"}

fig, ax = plt.subplots(figsize=(10, 5))
grouped_bars(ax, list(cols), {n: [m[c] for c in cols.values()] for n, m in km.items()},
             [GREY, NAVY, GREEN])
ax.set_ylim(0, 1.05); ax.set_ylabel("Test score")
ax.set_title("Distillation shifts the student toward sensitivity, not QWK")
ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.1))
plt.tight_layout(); plt.savefig(FIG_DIR / "fig4_kd_effect.png", dpi=200, bbox_inches="tight"); plt.show()
