from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.metrics import cohen_kappa_score, f1_score, recall_score

# ------------------------------------------------------------------ paths (change if needed)
RUNS = Path("runs")
FINAL_CSV = RUNS / "final_comparison_v3.csv"     # table with qwk, avg_GMAC, cpu_ms per model
CACHE_CSV = Path("splits_cached.csv")            # split used for every model
OUT = RUNS / "figures" / "paper"
OUT.mkdir(parents=True, exist_ok=True)

EXIT_RUNS = {"E3a": "e3", "E3b": "e3b_joint", "E4": "e4", "E5": "e5_effb0_joint", "E6": "e6_effb0_joint_ensKD"}
E4_T = 1.269          # temperature of E4 (printed when E4 was evaluated)
LABELS = [0, 1, 2, 3, 4]

NAVY, RED, GREY, GREEN, ORANGE = "#044D83", "#B5483A", "#9AABBA", "#2E8B6E", "#D9822B"
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                     "legend.fontsize": 7.5, "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("saved", OUT / f"{name}.pdf")


def decode(logits):
    return (1 / (1 + np.exp(-logits)) > 0.5).sum(1)


def grade_probs(logits):
    s = 1 / (1 + np.exp(-logits))
    s = np.minimum.accumulate(s, axis=1)                    # cumulative minimum
    s = np.concatenate([np.ones((len(s), 1)), s, np.zeros((len(s), 1))], 1)
    return np.clip(s[:, :-1] - s[:, 1:], 0, None)


te = pd.read_csv(CACHE_CSV)
te = te[te["split"] == "test"].reset_index(drop=True)
y_te = te["label"].to_numpy()

# ================================================================== 1. accuracy vs cost
df = pd.read_csv(FINAL_CSV)
short = {"mobilenet_v3_small": "MBV3-S", "shufflenet_v2_x1_0": "ShuffleNetV2", "E1 MobileNetV3-L": "E1",
         "E2 MobileNetV3-L + KD": "E2", "mobilenet_v2": "MBV2", "efficientnet_b0": "EffNet-B0",
         "resnet50": "ResNet-50", "ConvNeXt-T (teacher)": "ConvNeXt-T", "E3a frozen exit": "E3a",
         "E3b joint exit": "E3b", "E4 joint exit + KD": "E4", "E5 EffNet-B0 joint exit": "E5",
         "E6 EffNet-B0 exit + ensemble KD": "E6"}
df["name"] = df["model"].map(short).fillna(df["model"])
df = df.set_index("name")

# label position (offset in points) per model; move a label here if it overlaps
off_gmac = {"MBV3-S": (4, -9), "ShuffleNetV2": (-42, -11), "E1": (5, 2), "E2": (-4, -10), "MBV2": (5, -2),
            "EffNet-B0": (5, -3), "ResNet-50": (-6, -10), "ConvNeXt-T": (5, 2), "E3a": (5, -7),
            "E3b": (-17, 0), "E4": (-14, 2), "E5": (-13, -9), "E6": (-13, 3)}
off_ms = {"MBV3-S": (4, -9), "ShuffleNetV2": (-42, -11), "E1": (5, 2), "E2": (4, -9), "MBV2": (5, -2),
          "EffNet-B0": (5, -3), "ResNet-50": (-6, -10), "ConvNeXt-T": (5, 2), "E3a": (-18, -6),
          "E3b": (5, 1), "E4": (-14, 2), "E5": (-14, -6), "E6": (5, 2)}
pairs = [("E3a", "E1"), ("E3b", "E1"), ("E4", "E1"), ("E5", "EffNet-B0"), ("E6", "EffNet-B0")]

fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.7), sharey=True)
for ax, col, xlabel, off in [(axes[0], "avg_GMAC", "Average GMAC per image (log scale)", off_gmac),
                             (axes[1], "cpu_ms", "CPU latency, batch size 1 (ms, log scale)", off_ms)]:
    for a, b in pairs:   # gray arrow: static backbone -> its early-exit version
        if a in df.index and b in df.index:
            ax.annotate("", xy=(df.loc[a, col], df.loc[a, "qwk"]), xytext=(df.loc[b, col], df.loc[b, "qwk"]),
                        arrowprops=dict(arrowstyle="->", color="#BBBBBB", lw=0.7, shrinkA=4, shrinkB=5))
    for kind, marker, color, size, label in [("static", "o", GREY, 22, "Static"),
                                             ("early exit", "*", ORANGE, 70, "Early exit (ours)")]:
        sub = df[df["type"] == kind]
        ax.scatter(sub[col], sub["qwk"], marker=marker, s=size, color=color, linewidth=0.5, zorder=3,
                   edgecolor=NAVY if kind == "static" else "#8A4A10", label=label)
    for n, r in df.iterrows():
        ax.annotate(n, (r[col], r["qwk"]), textcoords="offset points", xytext=off.get(n, (5, 2)), fontsize=6.8,
                    fontweight="bold" if n in ("E4", "E6") else "normal")
    ax.set_xscale("log"); ax.set_xlabel(xlabel); ax.grid(alpha=0.25, which="both", lw=0.5)
axes[0].set_ylabel("Test QWK")
axes[0].set_ylim(df["qwk"].min() - 0.008, df["qwk"].max() + 0.008)
axes[0].set_title("(a) Accuracy vs. computation", fontsize=8)
axes[1].set_title("(b) Accuracy vs. CPU latency", fontsize=8)
axes[0].legend(frameon=False, loc="lower right")
fig.tight_layout()
save(fig, "fig_tradeoff")

# ================================================================== 2. effect of KD (E1, E2, teacher)
rows = {}
for name, run in [("E1 (MBV3-L)", "e1"), ("E2 = E1 + KD", "e2"), ("Teacher (ConvNeXt-T)", "teacher_convnext_t")]:
    p = decode(np.load(RUNS / run / "test_logits.npy"))
    rec = recall_score(y_te, p, labels=LABELS, average=None, zero_division=0)
    rows[name] = [cohen_kappa_score(y_te, p, weights="quadratic", labels=LABELS),
                  f1_score(y_te, p, labels=LABELS, average="macro", zero_division=0),
                  rec[1], float((p[y_te >= 1] >= 1).mean())]
    print(name, np.round(rows[name], 3))
cats = ["QWK", "Macro-F1", "Grade-1\nrecall", "Any-DR\nsensitivity"]
fig, ax = plt.subplots(figsize=(3.5, 2.3))
x, w = np.arange(4), 0.26
for i, ((name, vals), c) in enumerate(zip(rows.items(), [GREY, NAVY, GREEN])):
    bars = ax.bar(x + (i - 1) * w, vals, w, color=c, label=name)
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.015, f"{b.get_height():.3f}",
                ha="center", va="bottom", rotation=90, fontsize=5.8)
ax.set_xticks(x); ax.set_xticklabels(cats); ax.set_ylim(0, 1.1); ax.set_ylabel("Test score")
ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.16), fontsize=6.5, handlelength=1)
fig.tight_layout()
save(fig, "fig_kd_effect")

# ================================================================== 3. exit rate per camera
rates = {"BRSET (tabletop)": [], "mBRSET (handheld)": []}
for key, run in EXIT_RUNS.items():
    pr = pd.read_csv(RUNS / run / "test_predictions_grade0_only.csv")
    ex = pr["exited"].astype(str).str.lower().isin(["true", "1"])
    for ds, col in [("BRSET", "BRSET (tabletop)"), ("mBRSET", "mBRSET (handheld)")]:
        rates[col].append(100 * ex[pr["dataset"] == ds].mean())
    print(f"{key}: exit BRSET {rates['BRSET (tabletop)'][-1]:.1f}%, mBRSET {rates['mBRSET (handheld)'][-1]:.1f}%, "
          f"all {100 * ex.mean():.1f}%")
fig, ax = plt.subplots(figsize=(3.5, 2.2))
x, w = np.arange(len(EXIT_RUNS)), 0.38
for (lab, vals), dx, c in zip(rates.items(), [-w / 2, w / 2], [NAVY, RED]):
    bars = ax.bar(x + dx, vals, w, color=c, label=lab)
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{b.get_height():.1f}", ha="center", fontsize=6.3)
ax.set_xticks(x); ax.set_xticklabels(list(EXIT_RUNS)); ax.set_ylim(0, 100)
ax.set_ylabel("Test images that exit (%)")
ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.13))
fig.tight_layout()
save(fig, "fig_exit_by_camera")

# ================================================================== 4. premature severe exits of E4
pr = pd.read_csv(RUNS / "e4" / "test_predictions_grade0_only.csv")
ex = pr["exited"].astype(str).str.lower().isin(["true", "1"]).to_numpy()
bad = np.where(ex & (pr["label"].to_numpy() >= 3) & (pr["pred"].to_numpy() != pr["label"].to_numpy()))[0]
conf_file = RUNS / "e4" / "test_exit_logits.npy"
conf = grade_probs(np.load(conf_file) / E4_T).max(1) if conf_file.exists() else None
paths = pr["cache_path"] if "cache_path" in pr.columns else te["cache_path"]
print("E4 premature severe exits:", len(bad))
if len(bad):
    fig, axes = plt.subplots(1, len(bad), figsize=(2.4 * len(bad), 2.75))
    axes = np.atleast_1d(axes)
    for k, (ax, i) in enumerate(zip(axes, bad)):
        ax.imshow(Image.open(paths.iloc[i]).convert("RGB")); ax.axis("off")
        title = f"({chr(97 + k)}) {pr['dataset'].iloc[i]}, true grade {pr['label'].iloc[i]}\nexit: grade {pr['pred'].iloc[i]}"
        if conf is not None:
            title += f" (conf. {conf[i]:.2f})"
        ax.set_title(title, fontsize=7.5)
    fig.tight_layout()
    save(fig, "fig_premature_severe")