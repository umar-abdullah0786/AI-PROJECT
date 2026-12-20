"""Report figures from reports/results.json + reports/oof.npz.  Run: python -m src.make_figures"""
import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .data import ROOT

R = json.load(open(ROOT / "reports/results.json")); Z = np.load(ROOT / "reports/oof.npz", allow_pickle=True)
F = ROOT / "reports/figures"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
COL = {"Decision Tree": "#f2a600", "KNN": "#00b894", "Logistic Regression": "#257de0", "ANN (MLP)": "#f47230"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlecolor": INK, "axes.titleweight": "bold", "axes.titlesize": 11})
keeps = ["keep1.0", "keep0.75", "keep0.5", "keep0.3"]; xs = [100, 75, 50, 30]

# 1 robustness: accuracy vs share of symptoms reported
fig, ax = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
for a, v, t in zip(ax, ("plain", "aug"), ("Trained on original rows", "Trained with symptom-dropout augmentation")):
    for m, c in COL.items():
        y = [R["cv"][m][v]["acc"][k][0] * 100 for k in keeps]
        a.plot(xs, y, "-o", color=c, lw=2, ms=6, mec="white", mew=1.5)
        a.text(xs[-1] - 2, y[-1] + (3 if m != "Decision Tree" else -4) * (1 if m in ("ANN (MLP)",) else 1) , "", color=INK)
    a.set_title(t); a.set_xlabel("Share of the user's symptoms actually reported (%)"); a.invert_xaxis()
    a.set_ylim(0, 105); a.grid(axis="y", color=GRID); a.set_xticks(xs)
ax[0].set_ylabel("Top-1 accuracy, 5-fold CV (%)")
ax[1].legend(handles=[plt.Line2D([], [], color=c, marker="o", lw=2, mec="white", label=m) for m, c in COL.items()],
             frameon=False, loc="lower left", labelcolor=INK)
fig.tight_layout(); fig.savefig(F / "fig_robustness.png", dpi=200); plt.close(fig)

# 2 confusion matrix (final model, half of symptoms reported, out-of-fold)
fm = R["final_model"]; cls = list(Z["classes"])
P, y = Z[f"{fm}|aug|0.5|P"], Z[f"{fm}|aug|0.5|y"]; pr = P.argmax(1)
C = np.zeros((len(cls), len(cls))); [C.__setitem__((a, b), C[a, b] + 1) for a, b in zip(y, pr)]
C = C / C.sum(1, keepdims=True)
fig, ax = plt.subplots(figsize=(9, 8))
im = ax.imshow(C, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(len(cls))); ax.set_yticks(range(len(cls)))
ax.set_xticklabels(cls, rotation=90, fontsize=6); ax.set_yticklabels(cls, fontsize=6)
ax.set_xlabel("Predicted condition"); ax.set_ylabel("True condition")
ax.set_title(f"{fm}: row-normalised confusion matrix when only 50% of symptoms are reported")
fig.colorbar(im, fraction=0.04, label="Share of cases"); fig.tight_layout(); fig.savefig(F / "fig_confusion.png", dpi=200); plt.close(fig)

# 3 triage: asymmetric errors at 50% symptoms
T = R["triage"]["half"]; names = [("top1", "Top-1 only"), ("rule_tau0.10", "Safety rule τ = 0.10"), ("rule_tau0.05", "Safety rule τ = 0.05")]
mets = [("under", "Under-triage\n(any tier too low)"), ("serious_missed_as_routine", "Serious case sent\nto 'routine'"), ("over", "Over-triage\n(tier too high)")]
cols = ["#257de0", "#f47230", "#00b894"]
fig, ax = plt.subplots(figsize=(8, 4)); w = 0.26
for i, (k, lab) in enumerate(names):
    vals = [T[k][m] * 100 for m, _ in mets]
    b = ax.bar(np.arange(3) + (i - 1) * (w + 0.02), vals, w, color=cols[i], label=lab)
    for r, v in zip(b, vals): ax.text(r.get_x() + w / 2, v + 0.3, f"{v:.1f}%", ha="center", fontsize=8, color=INK)
ax.set_xticks(range(3)); ax.set_xticklabels([l for _, l in mets]); ax.set_ylabel("% of test cases")
ax.grid(axis="y", color=GRID); ax.set_axisbelow(True); ax.legend(frameon=False, labelcolor=INK)
ax.set_title("Safety-first triage rule trades extra warnings for fewer missed serious cases")
fig.tight_layout(); fig.savefig(F / "fig_triage.png", dpi=200); plt.close(fig)

# 4 abstention
fig, ax = plt.subplots(figsize=(6.5, 4))
rows = [r for r in R["abstain"]["half"] if r["selective_acc"] is not None]
ax.plot([r["coverage"] * 100 for r in rows], [r["selective_acc"] * 100 for r in rows], "-o", color="#257de0", lw=2, ms=5, mec="white")
for r in rows:
    if r["threshold"] in (0.0, 0.3, 0.5, 0.7):
        ax.annotate(f"confidence ≥ {r['threshold']:.0%}", (r["coverage"] * 100, r["selective_acc"] * 100), textcoords="offset points", xytext=(6, -12), fontsize=8, color=INK)
ax.set_xlabel("Cases answered (coverage, %)"); ax.set_ylabel("Top-1 accuracy on answered cases (%)")
ax.grid(color=GRID); ax.set_title("Declining low-confidence cases raises accuracy (50% symptoms)")
fig.tight_layout(); fig.savefig(F / "fig_abstain.png", dpi=200); plt.close(fig)
