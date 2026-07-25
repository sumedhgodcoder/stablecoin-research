import numpy as np, json, warnings
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib.colors import TwoSlopeNorm
from model import *

warnings.filterwarnings("ignore")
INK, MUT = "#12181F", "#6B7480"
BLUE, RED, GRN, AMB, GRY, PUR = ("#1D4E7C", "#B03A2E", "#1E7A54",
                                 "#B07D18", "#AEB6BF", "#5B4B8A")
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.6, "text.color": INK,
    "axes.labelcolor": INK, "xtick.color": MUT, "ytick.color": MUT,
    "axes.edgecolor": "#C6CCD2", "axes.linewidth": 0.7,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 230, "savefig.dpi": 230, "legend.frameon": False,
    "legend.fontsize": 7.5, "axes.titlesize": 9.2, "axes.labelsize": 8.4,
})


def panel(ax, lt, ttl):
    ax.set_title(f"{lt}   {ttl}", loc="left", fontweight="bold",
                 fontsize=9.0, pad=7, color=INK)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color="#E6EAEE", lw=0.7)


P = dict(PAR)
PI = np.linspace(0.22, 1.30, 28)
R = {}

# ============================================ two-moment calibration (Step 7)
ag, cb, dpc, fit = calib2(P)
R["calibration_fit"] = fit
P = dict(P); P["dp"] = dpc

base = sweep(ag, P, cb, PI)
R["thr_baseline"] = round(float(crossing(base["S"], base["T"])), 4)
maxerr = 0.0
for pe in PI:
    x, S = equil(ag, P, cb, pi_e=pe)
    maxerr = max(maxerr, abs(T_demand(ag, x) - sorting_stats(ag, x)["T_identity"]))
R["identity_max_abs_error"] = float(maxerr)

# ============================================ Fig 1: three regimes
reg = {}
for lab, kw in [("Positive sorting", {}),
                ("Zero sorting (permuted)", dict(permute_chi=True)),
                ("Zero loadings", dict(rho_is=0.0, rho_bs=0.0)),
                ("Negative sorting", dict(omega_bs=1.0, lam=-0.9))]:
    a = population(P, dp=dpc, **kw); c = calib1(a, P)
    reg[lab] = sweep(a, P, c, PI)
    i = int(np.argmin(abs(reg[lab]["S"] - .30)))
    R[f"beta_S30_{lab}"] = round(float(reg[lab]["beta"][i]), 5)

fig, axs = plt.subplots(1, 2, figsize=(9.4, 3.5))
a = axs[0]
a.plot(base["S"], 1 - base["S"], ls=(0, (5, 3)), c=INK, lw=1.6)
for lab, col in [("Positive sorting", RED), ("Zero sorting (permuted)", MUT),
                 ("Zero loadings", GRY), ("Negative sorting", GRN)]:
    a.plot(reg[lab]["S"], reg[lab]["T"], c=col, lw=2.2, label=lab)
a.text(.44, .60, "$1-S$", color=INK, fontsize=8, rotation=-25, fontweight="bold")
a.legend(loc="lower left")
a.set_xlabel("Migrated balance share $S$"); a.set_ylabel("Transmission $\\mathcal{T}$")
a.set_xlim(.05, .52); a.set_ylim(.25, 1.0)
a.xaxis.set_major_formatter(PercentFormatter(1))
a.yaxis.set_major_formatter(PercentFormatter(1))
panel(a, "a", "Four sorting regimes")

b = axs[1]
for lab, col in [("Positive sorting", RED), ("Zero sorting (permuted)", MUT),
                 ("Zero loadings", GRY), ("Negative sorting", GRN)]:
    b.plot(reg[lab]["S"], reg[lab]["beta"], c=col, lw=2.2)
b.axhline(0, c=INK, lw=1.0, ls=(0, (4, 3)))
b.set_xlabel("Migrated balance share $S$")
b.set_ylabel("Sorting coefficient $\\beta$")
b.set_xlim(.05, .52); b.xaxis.set_major_formatter(PercentFormatter(1))
panel(b, "b", "$\\beta$ is the whole departure from $1-S$")
fig.tight_layout(); fig.savefig("h1.png", bbox_inches="tight"); plt.close(fig)

# ============================================ Fig 2: lambda x omega map
lams = np.linspace(-0.9, 0.9, 13)
oms = np.linspace(0.0, 1.0, 13)
BET = np.zeros((len(lams), len(oms)))
Q = dict(P); Q["N"] = 20_000
for i, lm in enumerate(lams):
    for j, om in enumerate(oms):
        a2 = population(Q, lam=lm, omega_bs=om, dp=dpc)
        c2 = calib1(a2, Q, nit=20)
        x, _ = equil(a2, Q, c2, pi_e=0.55)
        BET[i, j] = sorting_stats(a2, x)["beta"]
R["frac_grid_negative_beta"] = round(float(np.mean(BET < 0)), 4)
R["beta_map_min"] = round(float(BET.min()), 4)
R["beta_map_max"] = round(float(BET.max()), 4)

fig, axs = plt.subplots(1, 2, figsize=(9.8, 3.6))
a = axs[0]
vm = float(np.abs(BET).max())
im = a.pcolormesh(oms, lams, BET, cmap="RdBu_r",
                  norm=TwoSlopeNorm(vcenter=0, vmin=-vm, vmax=vm),
                  shading="gouraud")
cs = a.contour(oms, lams, BET, levels=[0], colors=[INK], linewidths=1.7)
a.clabel(cs, fmt={0: "$\\beta=0$"}, fontsize=7.5)
a.scatter([P["omega_bs"]], [P["lam"]], s=48, c="white", edgecolors=INK,
          linewidths=1.4, zorder=5)
a.annotate("illustrative\ncalibration", (P["omega_bs"], P["lam"]),
           xytext=(8, 8), textcoords="offset points", fontsize=7.2, color=INK)
a.set_xlabel("$\\omega_{BS}$ — balance-sheet share of transmission")
a.set_ylabel("$\\lambda$ — corr(sophistication, leverage)")
a.set_title("a   Where the mechanism reverses", loc="left", fontweight="bold",
            fontsize=9.0, pad=7)
fig.colorbar(im, ax=a, label="$\\beta$", pad=.02)

b = axs[1]
for om, col in [(0.0, RED), (0.5, BLUE), (0.9, AMB), (1.0, GRN)]:
    j = int(np.argmin(abs(oms - om)))
    b.plot(lams, BET[:, j], c=col, lw=2.1, label=f"$\\omega_{{BS}}$ = {oms[j]:.2f}")
b.axhline(0, c=INK, lw=1.0, ls=(0, (4, 3)))
b.legend(loc="upper left")
b.set_xlabel("$\\lambda$ — corr(sophistication, leverage)")
b.set_ylabel("Sorting coefficient $\\beta$")
panel(b, "b", "Reversal needs both conditions jointly")
fig.tight_layout(); fig.savefig("h2.png", bbox_inches="tight"); plt.close(fig)

# ============================================ Fig 3: functional form
specs = [("pa", {}, "Participation $\\times$ allocation"),
         ("disc", {"gamma_disc": 25.0}, "Near-discrete"),
         ("ps", {"gamma_ps": 6.0}, "Portfolio share")]
SP = {}
for sp, extra, lab in specs:
    Q2 = dict(P); Q2.update(extra); Q2["spec"] = sp
    a3 = population(Q2, dp=dpc); c3 = calib1(a3, Q2, spec=sp)
    s3 = sweep(a3, Q2, c3, PI, spec=sp)
    SP[sp] = dict(lab=lab, **s3)
    i = int(np.argmin(abs(s3["S"] - .30)))
    R[f"spec_{sp}"] = dict(beta=round(float(s3["beta"][i]), 4),
                           rho=round(float(s3["rho"][i]), 4),
                           CV=round(float(s3["CV"][i]), 4),
                           sd_x=round(float(s3["sd_x"][i]), 4),
                           thr=(None if np.isnan(crossing(s3["S"], s3["T"]))
                                else round(float(crossing(s3["S"], s3["T"])), 4)))

fig, axs = plt.subplots(1, 4, figsize=(12.6, 3.0))
cols = {"pa": BLUE, "disc": PUR, "ps": AMB}
for ax, key, ylab, lt, ttl in [
        (axs[0], "beta", "$\\beta$", "a", "Sorting coefficient"),
        (axs[1], "rho", "$\\rho_w(\\chi,x)$", "b", "Correlation"),
        (axs[2], "CV", "$CV_w(\\chi)$", "c", "Elasticity dispersion"),
        (axs[3], "sd_x", "$\\sigma_w(x)$", "d", "Migration concentration")]:
    for sp, _, lab in specs:
        ax.plot(SP[sp]["S"], SP[sp][key], c=cols[sp], lw=2.0, label=lab)
    ax.set_xlabel("Migrated share $S$"); ax.set_ylabel(ylab)
    ax.set_xlim(.05, .52); ax.xaxis.set_major_formatter(PercentFormatter(1))
    panel(ax, lt, ttl)
axs[0].axhline(0, c=INK, lw=.8, ls=":"); axs[0].legend(loc="upper left", fontsize=6.8)
fig.text(.5, -.05, "$\\beta = \\rho_w(\\chi,x)\\cdot CV_w(\\chi)\\cdot\\sigma_w(x)$ — "
         "migration concentration drives the functional-form sensitivity.",
         ha="center", fontsize=7.5, color=MUT)
fig.tight_layout(); fig.savefig("h3.png", bbox_inches="tight"); plt.close(fig)

# ============================================ Fig 4: robustness (Steps 7, 9)
S0s = np.linspace(0.036, 0.143, 9)
bS0 = []
for s0 in S0s:
    Q3 = dict(P); Q3["S0"] = float(s0)
    a4 = population(Q3, dp=dpc); c4 = calib1(a4, Q3)
    x, _ = equil(a4, Q3, c4, pi_e=0.55)
    bS0.append(sorting_stats(a4, x)["beta"])
R["beta_over_S0_range"] = [round(float(v), 4) for v in bS0]

fshares = [0.0, 0.05, 0.10, 0.20, 0.30]
bF = []
for fs in fshares:
    a5 = population(P, firm_share=fs, dp=dpc); c5 = calib1(a5, P)
    x, _ = equil(a5, P, c5, pi_e=0.55)
    bF.append(sorting_stats(a5, x)["beta"])
R["beta_over_firm_share"] = [round(float(v), 4) for v in bF]

variants = []
a6 = population(P, dp=dpc); c6 = calib1(a6, P)
x, _ = equil(a6, P, c6, pi_e=0.55)
variants.append(("Baseline", sorting_stats(a6, x)["beta"]))
x, _ = equil(a6, P, c6, pi_e=0.55, phi=0.0)
variants.append(("No network effect", sorting_stats(a6, x)["beta"]))
x, _ = equil(a6, P, c6, pi_e=0.55, zeta=0.0)
variants.append(("No infra. feedback", sorting_stats(a6, x)["beta"]))
x, _ = equil(a6, P, c6, pi_e=0.55, r_s=0.04)
variants.append(("Yield-bearing coin", sorting_stats(a6, x)["beta"]))
R["variants"] = {k: round(float(v), 4) for k, v in variants}

fig, axs = plt.subplots(1, 3, figsize=(11.4, 3.1))
a = axs[0]
a.plot(S0s, bS0, "o-", c=BLUE, lw=2.0, ms=4)
a.axhline(0, c=INK, lw=.9, ls=":")
a.axvline(0.08, c=RED, lw=1.1, ls=(0, (4, 2)))
a.annotate("display value", (0.08, min(bS0)), xytext=(6, 6),
           textcoords="offset points", color=RED, fontsize=7.2)
a.set_xlabel("Baseline adoption $S_0$"); a.set_ylabel("$\\beta$ at $\\pi^e=0.55$")
a.set_ylim(0, max(bS0) * 1.15)
a.xaxis.set_major_formatter(PercentFormatter(1))
panel(a, "a", "Across full $S_0$ range")

b = axs[1]
b.plot(fshares, bF, "o-", c=GRN, lw=2.0, ms=4)
b.axhline(0, c=INK, lw=.9, ls=":")
b.set_xlabel("Firm / exporter share of agents"); b.set_ylabel("$\\beta$")
b.set_ylim(0, max(bF) * 1.15)
b.xaxis.set_major_formatter(PercentFormatter(1))
panel(b, "b", "Non-household agents dilute")

c = axs[2]
names = [k for k, _ in variants]; vals = [v for _, v in variants]
c.barh(range(len(names)), vals, color=[BLUE, AMB, GRN, PUR], height=.6)
c.set_yticks(range(len(names))); c.set_yticklabels(names, fontsize=7.4)
c.invert_yaxis(); c.axvline(0, c=INK, lw=.9)
c.set_xlabel("$\\beta$ at $\\pi^e=0.55$")
c.xaxis.grid(True, color="#E6EAEE", lw=.7); c.yaxis.grid(False)
c.set_title("c   Structural variants", loc="left", fontweight="bold",
            fontsize=9.0, pad=7)
fig.tight_layout(); fig.savefig("h4.png", bbox_inches="tight"); plt.close(fig)

# ============================================ Fig 5: validation
Nlist = [5000, 10000, 20000, 40000, 80000]
mu, sd = [], []
for N in Nlist:
    th = []
    for s_ in range(6):
        Q4 = dict(P); Q4["N"] = N
        a7 = population(Q4, seed=s_ + 1, dp=dpc); c7 = calib1(a7, Q4)
        r7 = sweep(a7, Q4, c7, np.linspace(0.22, 1.20, 22))
        t = crossing(r7["S"], r7["T"])
        if not np.isnan(t): th.append(t)
    mu.append(np.mean(th)); sd.append(np.std(th))
R["N_convergence"] = {int(n): dict(mean=round(float(m), 4), sd=round(float(s), 5))
                      for n, m, s in zip(Nlist, mu, sd)}
R["permutation_max_abs_beta"] = round(
    float(np.max(np.abs(reg["Zero sorting (permuted)"]["beta"]))), 5)

fig, axs = plt.subplots(1, 2, figsize=(9.4, 3.2))
a = axs[0]
a.errorbar(Nlist, mu, yerr=sd, fmt="o-", c=BLUE, ms=5, lw=1.8, capsize=3)
a.set_xscale("log"); a.set_xlabel("Number of agents $N$ (log scale)")
a.set_ylabel("Threshold, mean $\\pm$ s.d., 6 seeds")
a.yaxis.set_major_formatter(PercentFormatter(1))
a.axvline(40_000, c=RED, lw=1.1, ls=(0, (4, 2)))
panel(a, "a", "Agent-count convergence")

b = axs[1]
b.plot(reg["Zero sorting (permuted)"]["S"], reg["Zero sorting (permuted)"]["beta"],
       c=MUT, lw=2.1, label="Permuted $\\chi$")
b.plot(reg["Zero loadings"]["S"], reg["Zero loadings"]["beta"],
       c=GRY, lw=2.1, ls=(0, (4, 2)), label="Both loadings zero")
b.plot(base["S"], base["beta"], c=RED, lw=2.1, label="Baseline")
b.axhline(0, c=INK, lw=1.0, ls=(0, (4, 3))); b.legend(loc="upper left")
b.set_xlabel("Migrated share $S$"); b.set_ylabel("$\\beta$")
b.set_xlim(.05, .52); b.xaxis.set_major_formatter(PercentFormatter(1))
panel(b, "b", "Two independent zero-sorting checks")
fig.tight_layout(); fig.savefig("h5.png", bbox_inches="tight"); plt.close(fig)

json.dump(R, open("results_v4.json", "w"), indent=2, default=str)
for k, v in R.items():
    print(f"{k:30s} {v}")
