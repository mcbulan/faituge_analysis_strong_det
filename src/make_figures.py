#!/usr/bin/env python3
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams.update({"font.family": "serif", "font.size": 6.5, "axes.linewidth": 0.5})
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import *
A = AN + os.sep; O = FIGS + os.sep
R = pd.read_csv(A + "subject_results_all.csv")
spec = [("personal","H_scratch","Simple baseline","x"), ("global","S1_scratch","Pelvis, global","s"),
        ("personal","S1_scratch","Pelvis, personal","o"), ("personal","S1_distilled","Pelvis, personal + distilled","D"),
        ("personal","T_teacher","Eight sensors (teacher)","^")]
def rho_fig(env, xlim, name):
    fig, axs = plt.subplots(2, 1, figsize=(3.4, 2.75), sharex=True)
    for ax, mf, tt in zip(axs, (0.0, 0.5), ("(a) Whole run after baseline", "(b) Second half of run")):
        r = R[(R.mf == mf) & (R.env == env)]
        for i, (n, m, lab, mk) in enumerate(spec):
            g = r[(r.norm == n) & (r.model == m)].sort_values("sub")
            ax.scatter(g.rho, np.full(len(g), i) + np.linspace(-.2, .2, len(g)), marker=mk, s=9,
                       facecolors="none" if mk != "x" else "k", edgecolors="k", linewidths=.5)
            ax.plot([g.rho.median()] * 2, [i - .33, i + .33], "k-", lw=1.4)
        ax.set_yticks(range(len(spec))); ax.set_yticklabels([s[2] for s in spec], fontsize=6)
        ax.invert_yaxis(); ax.axvline(0, color="gray", lw=.5); ax.set_xlim(*xlim)
        ax.set_title(tt, fontsize=6.5, pad=2, loc="left")
    axs[1].set_xlabel("Spearman correlation with run progress", fontsize=6.5)
    plt.tight_layout(pad=0.4); plt.savefig(O + name, dpi=300); plt.close()
rho_fig("outdoor", (-0.6, 1.05), "fig_subject_rho_outdoor.png")
rho_fig("indoor", (-0.2, 1.05), "fig_subject_rho_indoor.png")

pr = pd.read_csv(A + "preds_mf0.0.csv")
pr = pr[(pr.env == "outdoor") & (pr.norm == "personal") & (pr.model == "S1_distilled")]
subs = sorted(pr["sub"].unique())
fig, axs = plt.subplots(4, 4, figsize=(3.4, 2.7), sharex=True, sharey=True)
for ax, s in zip(axs.ravel(), subs):
    g = pr[pr["sub"] == s].sort_values("t_frac"); ax.plot(g.t_frac, g.pred, color="0.55", lw=.5)
    k = max(3, len(g) // 8); sm = pd.Series(g.pred.values).rolling(k, center=True, min_periods=1).mean().values
    ax.plot(g.t_frac, sm, "k-", lw=0.9); ax.plot([.1, 1], [.1, 1], "k:", lw=.6)
    ax.set_ylim(-0.5, 2.0); ax.set_title(s.replace("SDI", "S"), fontsize=5.5, pad=1)
    ax.tick_params(labelsize=5, length=2, pad=1)
for ax in axs.ravel()[len(subs):]: ax.axis("off")
fig.text(.5, .008, "Normalized run time", ha="center", fontsize=6.5); fig.text(.008, .5, "Progression index", va="center", rotation=90, fontsize=6.5)
plt.tight_layout(rect=(.03, .03, 1, 1), pad=0.3, h_pad=0.4, w_pad=0.3); plt.savefig(O + "fig_curves_outdoor.png", dpi=300); plt.close()

# is akisi: dikey iki seritli
fig, ax = plt.subplots(figsize=(3.4, 3.7)); ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
def box(x, y, w, h, t, ls="-", fs=5.6, lw=0.8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=1.0", ec="black", fc="white", ls=ls, lw=lw))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, family="serif", linespacing=1.2)
def arr(x1, y1, x2, y2, ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=6, color="black", lw=0.7, ls=ls))
H = 11.5; ys = [76, 60, 44, 28, 12]; xl, wl = 1, 42; xr, wr = 57, 42
ax.text(xl, 97, "Deployed model", fontsize=6.5, weight="bold", family="serif")
ax.text(xr, 97, "Training-time teacher", fontsize=6.5, weight="bold", family="serif")
L = ["Pelvis IMU", "10 s windows,\n10 features", "Personal baseline\nz-score, first 180 s", "Ridge student\n(light, causal)", "Progression index\nper window"]
for i, (y, t) in enumerate(zip(ys, L)): box(xl, y, wl, H, t, lw=1.6 if i == 4 else 0.8)
for i in range(4): arr(xl + wl / 2, ys[i] - 0.4, xl + wl / 2, ys[i + 1] + H + 0.4)
Rt = ["Eight IMUs\n(training only)", "80 features\nper window", "Personal baseline\nz-score", "Ridge teacher,\nout-of-fold predictions"]
for y, t in zip(ys[:4], Rt): box(xr, y, wr, H, t, ls="--")
for i in range(3): arr(xr + wr / 2, ys[i] - 0.4, xr + wr / 2, ys[i + 1] + H + 0.4, "--")
# read disstilation: from the teacher's last box to the student
arr(xr - 0.4, ys[3] + H / 2, xl + wl + 0.4, ys[3] + H / 2, "--")
ax.text((xl + wl + xr) / 2, ys[3] + H / 2 + 2.2, "soft\ntarget", fontsize=5, ha="center", va="bottom", style="italic", family="serif")
# asagi akis
ax.add_patch(FancyBboxPatch((xl, 0.5), wl, 8.2, boxstyle="round,pad=0.2,rounding_size=1.0", ec="black", fc="none", ls=":", lw=0.8))
ax.text(xl + wl / 2, 4.6, "Assist adaptation\n(not evaluated)", ha="center", va="center", fontsize=5.2, style="italic", family="serif")
arr(xl + wl / 2, ys[4] - 0.4, xl + wl / 2, 9.2, ":")
ax.text(xr + wr / 2, 4.6, "Teacher is not used\nat deployment", ha="center", va="center", fontsize=5.2, style="italic", family="serif")
fig.savefig(O + "fig1_workflow.png", dpi=300, bbox_inches="tight", pad_inches=0.03, facecolor="white"); plt.close()
print("ok")
