"""v0.5 block: exposure-function generality and wealth-loading sensitivity.
Appended to the replication suite; produces Figure 6 (h6.png)."""
import numpy as np, json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from model import *

INK, MUT = "#12181F", "#6B7480"
BLUE, RED, GRN, AMB, PUR = "#1D4E7C", "#B03A2E", "#1E7A54", "#B07D18", "#5B4B8A"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.6,
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUT,
    "ytick.color": MUT, "axes.edgecolor": "#C6CCD2", "axes.linewidth": 0.7,
    "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 230,
    "savefig.dpi": 230, "legend.frameon": False, "legend.fontsize": 7.4})

def panel(ax, lt, ttl):
    ax.set_title(f"{lt}   {ttl}", loc="left", fontweight="bold", fontsize=9.0,
                 pad=7, color=INK)
    ax.set_axisbelow(True); ax.yaxis.grid(True, color="#E6EAEE", lw=0.7)

P = dict(PAR); P["N"] = 30_000
ag = population(P); cb = calib1(ag, P)
x, S = equil(ag, P, cb, pi_e=0.55)
base_beta = sorting_stats(ag, x)["beta"]
R = {"base_beta": round(float(base_beta), 5)}

FORMS = [("linear", {"theta": 1.0}, "$g=1-x$ (baseline)", INK),
         ("linear", {"theta": 0.6}, "$g=1-0.6x$", BLUE),
         ("floor",  {"m": 0.25},    "$g$ with floor $m=0.25$", GRN),
         ("convex", {"kappa": 2.0}, "$g=(1-x)^2$", AMB),
         ("concave",{"kappa": 0.5}, "$g=1-x^{0.5}$", PUR)]

fig, axs = plt.subplots(1, 4, figsize=(14.4, 3.2))

a = axs[0]
xs = np.linspace(0, 1, 200)
for f, kw, lab, col in FORMS:
    a.plot(xs, exposure(xs, form=f, **kw), c=col, lw=2.0, label=lab)
a.set_xlabel("Migrated share $x_i$"); a.set_ylabel("Exposure $g(x_i)$")
a.legend(loc="lower left"); a.set_xlim(0, 1); a.set_ylim(0, 1)
panel(a, "a", "Alternative exposure functions")

b = axs[1]
names, bg, err = [], [], []
for f, kw, lab, col in FORMS:
    st = sorting_stats_general(ag, x, form=f, **kw)
    names.append(lab); bg.append(st["beta_g"])
    err.append(abs(st["T_direct"] - st["T_identity"]))
b.barh(range(len(names)), bg, color=[c for _,_,_,c in FORMS], height=.6)
b.set_yticks(range(len(names))); b.set_yticklabels(names, fontsize=7.0)
b.invert_yaxis(); b.axvline(0, c=INK, lw=.9)
b.set_xlabel("$\\beta_g$ at $S=36\\%$")
b.xaxis.grid(True, color="#E6EAEE", lw=.7); b.yaxis.grid(False)
b.set_title("b   Sign is invariant to $g$", loc="left", fontweight="bold",
            fontsize=9.0, pad=7)
R["beta_g_by_form"] = {n: round(float(v), 5) for n, v in zip(names, bg)}
R["identity_max_err_general"] = float(max(err))

c = axs[2]
wcs = np.linspace(0.4, -0.9, 14)
bw, rr = [], []
for wc in wcs:
    a2 = population(P, w_chi=float(wc)); c2 = calib1(a2, P, nit=24)
    x2, _ = equil(a2, P, c2, pi_e=0.55)
    bw.append(sorting_stats(a2, x2)["beta"])
    rr.append(np.corrcoef(np.log(a2["w"]), np.log(a2["chi"]))[0, 1])
c.plot(rr, bw, "o-", c=RED, lw=2.0, ms=4)
c.axhline(0, c=INK, lw=.9, ls=":")
c.axvline(0, c=MUT, lw=.9, ls=(0, (4, 2)))
c.annotate("high-balance depositors\nless rate-sensitive", (-0.35, max(bw)*0.72),
           fontsize=7.0, color=MUT, ha="center")
c.set_xlabel("corr($\\log w$, $\\log\\chi$)"); c.set_ylabel("$\\beta$")
panel(c, "c", "Wealth loading on responsiveness")
R["beta_vs_wealth_loading"] = {round(float(r), 3): round(float(v), 4)
                               for r, v in zip(rr, bw)}

# ---- panel d: household-heterogeneous exposure g_i = g(x_i, lev_i) ----
d = axs[3]
psis = np.linspace(0, 0.8, 9)
for lam, col, lab in [(-0.6, BLUE, "$\\lambda=-0.6$"), (0.0, INK, "$\\lambda=0$"),
                      (0.6, RED, "$\\lambda=+0.6$")]:
    a3 = population(P, lam=float(lam)); c3 = calib1(a3, P, nit=24)
    x3, _ = equil(a3, P, c3, pi_e=0.55)
    ys = [sorting_stats_g(a3, x3, exposure_het(x3, a3["lev"], psi=float(p)))["beta_g"]
          for p in psis]
    d.plot(psis, ys, "o-", c=col, lw=2.0, ms=3.5, label=lab)
    if abs(lam) < 1e-9:
        R["beta_g_het_lam0"] = {round(float(p), 2): round(float(v), 5)
                                for p, v in zip(psis, ys)}
    if abs(lam - 0.6) < 1e-9:
        R["beta_g_het_lam06"] = {round(float(p), 2): round(float(v), 5)
                                 for p, v in zip(psis, ys)}
d.axhline(0, c=INK, lw=.9, ls=":")
d.legend(loc="upper right")
d.set_xlabel("$\\psi$ — leverage loading on exposure")
d.set_ylabel("$\\beta_g$")
panel(d, "d", "Household-level exposure heterogeneity")
fig.tight_layout(); fig.savefig("h6.png", bbox_inches="tight"); plt.close(fig)

json.dump(R, open("results_v5_exposure.json", "w"), indent=2)
for k, v in R.items(): print(f"{k:28s} {v}")
