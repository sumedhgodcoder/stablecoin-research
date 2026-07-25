"""
Selective migration and monetary transmission — v0.4

Addresses the remaining referee points:

STEP 8 (principal change). v0.3 drove adoption AND responsiveness from a
single latent sophistication index, which can mechanically manufacture
sorting. v0.4 uses THREE independent latent dimensions:

    soph   financial sophistication  -> adoption, substitution elasticity
    lev    leverage / constraint     -> balance-sheet elasticity
    wealth own component beyond soph -> adoption scale, balance weights

with corr(soph, lev) = lambda a FREE parameter. This permits agent types
v0.3 could not represent:
    - wealthy but rate-insensitive
    - sophisticated, high portfolio sensitivity, low spending sensitivity
    - indebted, high spending sensitivity, low adoption
Plus a firm/exporter type with high cross-border benefit and low spending
elasticity.

Structural consequence: when lev is INDEPENDENT of soph, the balance-sheet
channel adds no covariance with adoption. It dilutes beta (raising E[chi])
but cannot reverse its sign. Reversal requires lambda < 0. This is a
sharper and more testable claim than v0.3's.

STEP 7. Two free parameters calibrated against two moments, fit reported.
STEP 9. no-network, stablecoin-yield, and firm-share robustness.
"""

import numpy as np

PAR = dict(
    N=40_000,
    r_p=0.37, pt=0.80, r_s=0.0, pi_e=0.20,
    beta_b=0.55, phi=2.00, zeta=0.50, kappa=0.12, gamma=3.0,
    ap=-2.2, dp=2.6, dw=0.45,          # adoption: sophistication + wealth
    ws=0.55, c_sd=0.10, sigma_w=1.0,
    chi_skew=1.25,
    rho_is=0.85,          # soph -> intertemporal substitution elasticity
    rho_bs=0.80,          # lev  -> balance-sheet elasticity (positive in lev)
    w_chi=0.00,           # wealth loading on responsiveness; NEGATIVE encodes
                          # evidence that high-balance depositors are relatively
                          # rate-INSENSITIVE
    lam=0.0,              # corr(soph, lev)   <-- KEY NEW PARAMETER
    omega_bs=0.40,
    firm_share=0.00,      # fraction of agents that are firms/exporters
    firm_b=0.75, firm_chi=0.35,
    S0=0.08, conc_target=0.60,   # moments: adoption level, top-decile share
    spec="pa",
)


def Ew(w, v):
    return float(np.sum(w * v) / np.sum(w))


# ---------------------------------------------------------------- diagnostics
def sorting_stats(ag, x):
    w, chi = ag["w"], ag["chi"]
    mchi, mx = Ew(w, chi), Ew(w, x)
    cov = Ew(w, chi * x) - mchi * mx
    sx = np.sqrt(Ew(w, (x - mx) ** 2))
    sc = np.sqrt(Ew(w, (chi - mchi) ** 2))
    beta = cov / mchi
    return dict(S=mx, cov=cov, beta=beta,
                rho=(cov / (sx * sc) if sx * sc > 0 else 0.0),
                CV=sc / mchi, sd_x=sx, T_identity=1 - mx - beta)


def T_demand(ag, x):
    w, chi = ag["w"], ag["chi"]
    return float(np.sum(w * chi * (1 - x)) / np.sum(w * chi))


def concentration(ag, x):
    """Share of migrated balances held by the top wealth decile."""
    w = ag["w"]; mig = w * x
    k = max(int(0.10 * len(w)), 1)
    top = np.argsort(-w)[:k]
    return float(mig[top].sum() / max(mig.sum(), 1e-12))


# ---------------------------------------------------------------- population
def population(P=PAR, seed=7, lam=None, omega_bs=None, rho_is=None,
               rho_bs=None, firm_share=None, permute_chi=False,
               dp=None, w_chi=None, cbar_unused=None):
    rng = np.random.default_rng(seed)
    N = P["N"]
    lam = P["lam"] if lam is None else lam
    omega_bs = P["omega_bs"] if omega_bs is None else omega_bs
    rho_is = P["rho_is"] if rho_is is None else rho_is
    rho_bs = P["rho_bs"] if rho_bs is None else rho_bs
    firm_share = P["firm_share"] if firm_share is None else firm_share
    dp = P["dp"] if dp is None else dp
    w_chi = P.get("w_chi", 0.0) if w_chi is None else w_chi

    # --- three latent dimensions -------------------------------------
    soph = rng.standard_normal(N)
    z = rng.standard_normal(N)
    lev = lam * soph + np.sqrt(max(1 - lam ** 2, 0)) * z      # corr = lam
    nu = rng.standard_normal(N)
    lw = P["sigma_w"] * (P["ws"] * soph + np.sqrt(1 - P["ws"] ** 2) * nu)
    w = np.exp(lw); w /= w.mean()
    lwz = (lw - lw.mean()) / lw.std()

    # --- adoption propensity: sophistication AND wealth ---------------
    p = 1 / (1 + np.exp(-(P["ap"] + dp * soph + P["dw"] * lwz)))
    b = rng.beta(1.4, 5.0, N)

    # --- responsiveness: two channels on DIFFERENT dimensions ---------
    u1, u2 = rng.standard_normal(N), rng.standard_normal(N)
    s_is = rho_is * soph + np.sqrt(max(1 - rho_is ** 2, 0)) * u1
    s_bs = rho_bs * lev + np.sqrt(max(1 - rho_bs ** 2, 0)) * u2
    chi_is = np.exp(P["chi_skew"] * s_is); chi_is /= chi_is.mean()
    chi_bs = np.exp(P["chi_skew"] * s_bs); chi_bs /= chi_bs.mean()
    chi = (1 - omega_bs) * chi_is + omega_bs * chi_bs
    if abs(w_chi) > 1e-12:                  # wealth loading on responsiveness
        chi = chi * np.exp(w_chi * lwz)
    chi /= chi.mean()

    # --- firm / exporter type ----------------------------------------
    is_firm = np.zeros(N, dtype=bool)
    if firm_share > 0:
        nf = int(firm_share * N)
        idx = rng.choice(N, nf, replace=False)
        is_firm[idx] = True
        b = b.copy(); b[idx] = P["firm_b"]
        chi = chi.copy(); chi[idx] = P["firm_chi"]
        chi /= Ew(w, chi)

    if permute_chi:
        chi = rng.permutation(chi)

    return dict(w=w, p=p, b=b, chi=chi, soph=soph, lev=lev,
                is_firm=is_firm, lwz=lwz)


def net_sorting_corr(ag):
    return float(np.corrcoef(ag["soph"], np.log(ag["chi"]))[0, 1])


# ---------------------------------------------------------------- adoption
def _B(ag, P, S, cbar, pi_e=None, r_d=None, r_s=None, cvec_add=0.0,
       beta_mult=1.0, zeta=None, phi=None):
    pi_e = P["pi_e"] if pi_e is None else pi_e
    r_d = P["r_p"] * P["pt"] if r_d is None else r_d
    r_s = P["r_s"] if r_s is None else r_s
    zeta = P["zeta"] if zeta is None else zeta
    phi = P["phi"] if phi is None else phi
    c = np.clip(cbar - P["c_sd"] * ag["soph"], 0.01, None) + cvec_add
    return ((r_s + pi_e) - r_d + beta_mult * P["beta_b"] * ag["b"]
            + phi * S - P["kappa"] - c * (1 - zeta * S))


def alloc(ag, P, S, cbar, spec=None, **kw):
    spec = P.get("spec", "pa") if spec is None else spec
    B = _B(ag, P, S, cbar, **kw)
    if spec == "pa":
        return ag["p"] / (1 + np.exp(-P["gamma"] * B))
    if spec == "disc":
        return ag["p"] / (1 + np.exp(-P.get("gamma_disc", 25.0) * B))
    if spec == "ps":
        return 1 / (1 + np.exp(-P.get("gamma_ps", 6.0) * B))
    raise ValueError(spec)


def equil(ag, P, cbar, S_init=0.08, damp=0.35, tol=1e-10, maxit=600,
          spec=None, **kw):
    S = S_init
    for _ in range(maxit):
        x = alloc(ag, P, S, cbar, spec, **kw)
        Sn = Ew(ag["w"], x)
        if abs(Sn - S) < tol:
            S = Sn; break
        S = damp * Sn + (1 - damp) * S
    x = alloc(ag, P, S, cbar, spec, **kw)
    return x, Ew(ag["w"], x)


# ------------------------------------------------- two-moment calibration
def calib1(ag, P, target=None, spec=None, nit=32, **kw):
    """One parameter (cbar) against one moment (S0)."""
    target = P["S0"] if target is None else target
    lo, hi = -3.0, 4.0; m = 0.0
    for _ in range(nit):
        m = 0.5 * (lo + hi)
        _, S = equil(ag, P, m, spec=spec, **kw)
        if S > target: lo = m
        else: hi = m
    return m


def calib2(P, seed=7, nit_out=14, **popkw):
    """
    Two free parameters (cbar, dp) against two moments:
      moment 1: baseline adoption share S0
      moment 2: share of migrated balances held by the top wealth decile
    Returns (ag, cbar, dp, fit) where fit reports both moments and errors.
    """
    lo, hi = 1.0, 5.0                       # search over dp
    dp = P["dp"]; ag = None; cb = 0.0
    for _ in range(nit_out):
        dp = 0.5 * (lo + hi)
        ag = population(P, seed=seed, dp=dp, **popkw)
        cb = calib1(ag, P, nit=26)
        x, _ = equil(ag, P, cb)
        if concentration(ag, x) > P["conc_target"]:
            hi = dp                          # too concentrated -> lower dp
        else:
            lo = dp
    x, S = equil(ag, P, cb)
    fit = dict(S0_target=P["S0"], S0_fit=round(S, 5),
               conc_target=P["conc_target"],
               conc_fit=round(concentration(ag, x), 5),
               cbar=round(cb, 4), dp=round(dp, 4))
    fit["S0_abs_err"] = round(abs(fit["S0_fit"] - P["S0"]), 6)
    fit["conc_abs_err"] = round(abs(fit["conc_fit"] - P["conc_target"]), 6)
    return ag, cb, dp, fit


# ---------------------------------------------------------------- sweep
def sweep(ag, P, cbar, pi_grid, spec=None, **kw):
    S, T, beta, rho, cv, sdx = [], [], [], [], [], []
    Sp = 0.05
    for pe in pi_grid:
        x, s = equil(ag, P, cbar, S_init=Sp, spec=spec, pi_e=pe, **kw)
        st = sorting_stats(ag, x)
        S.append(s); T.append(T_demand(ag, x)); beta.append(st["beta"])
        rho.append(st["rho"]); cv.append(st["CV"]); sdx.append(st["sd_x"])
        Sp = s
    return {k: np.array(v) for k, v in
            dict(S=S, T=T, beta=beta, rho=rho, CV=cv, sd_x=sdx).items()}


def crossing(S, y, lvl=0.5):
    S, y = np.asarray(S), np.asarray(y)
    i = np.where(y <= lvl)[0]
    if len(i) == 0 or i[0] == 0:
        return np.nan
    i = i[0]
    return float(np.interp(lvl, [y[i], y[i - 1]], [S[i], S[i - 1]]))


# ======================================================================
# v0.5 additions: general exposure function and wealth loading on chi
# ======================================================================

def exposure(x, form="linear", theta=1.0, m=0.0, kappa=1.0):
    """
    g(x) = share of an agent's policy responsiveness still exposed to the
    domestic rate after migrating share x.

    'linear'  g = 1 - theta*x     partial insulation (theta<1)
    'floor'   g = m + (1-m)(1-x)  minimum exposure m even at full migration
    'convex'  g = (1-x)^kappa     exposure falls slowly then fast (kappa>1)
    'concave' g = 1 - x^kappa     exposure falls fast then slowly (kappa<1)

    The baseline of the paper is form='linear', theta=1, i.e. g(x)=1-x.
    """
    x = np.clip(x, 0.0, 1.0)
    if form == "linear":
        return 1.0 - theta * x
    if form == "floor":
        return m + (1.0 - m) * (1.0 - x)
    if form == "convex":
        return (1.0 - x) ** kappa
    if form == "concave":
        return 1.0 - x ** kappa
    raise ValueError(form)


def T_general(ag, x, **gkw):
    """T = E_w[chi g(x)] / E_w[chi]."""
    g = exposure(x, **gkw)
    w, chi = ag["w"], ag["chi"]
    return float(np.sum(w * chi * g) / np.sum(w * chi))


def sorting_stats_general(ag, x, **gkw):
    """
    General decomposition:  T = E_w[g] + Cov_w(chi,g)/E_w[chi].
    Reported as T = Gbar - beta_g with beta_g = -Cov_w(chi,g)/E_w[chi],
    so beta_g > 0 means transmission falls faster than average exposure.
    """
    g = exposure(x, **gkw)
    w, chi = ag["w"], ag["chi"]
    mchi, mg = Ew(w, chi), Ew(w, g)
    cov = Ew(w, chi * g) - mchi * mg
    beta_g = -cov / mchi
    return dict(Gbar=mg, beta_g=beta_g, T_identity=mg - beta_g,
                T_direct=float(np.sum(w * chi * g) / np.sum(w * chi)))


def exposure_het(x, lev, psi=0.0, theta0=1.0):
    """
    Household-specific exposure  g_i = 1 - theta_i x_i,
    theta_i = theta0 - psi * standardised leverage.

    psi > 0 encodes that a leveraged household is insulated LESS by
    migrating: its policy exposure runs through the domestic borrowing
    rate, which migrating liquid balances does not sever. psi = 0
    recovers the homogeneous g(x) = 1 - theta0 * x.
    """
    lz = (lev - lev.mean()) / (lev.std() + 1e-12)
    th = np.clip(theta0 - psi * lz, 0.0, 1.0)
    return np.clip(1.0 - th * x, 0.0, 1.0)


def sorting_stats_g(ag, x, g):
    """General decomposition for an arbitrary exposure vector g_i."""
    w, chi = ag["w"], ag["chi"]
    mchi, mg = Ew(w, chi), Ew(w, g)
    cov = Ew(w, chi * g) - mchi * mg
    beta_g = -cov / mchi
    return dict(Gbar=mg, beta_g=beta_g, T_identity=mg - beta_g,
                T_direct=float(np.sum(w * chi * g) / np.sum(w * chi)))
