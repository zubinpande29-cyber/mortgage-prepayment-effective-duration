"""Mortgage prepayment (PSA / rate-driven CPR) and effective duration / OAS.
Run: python3 mbs_prepay.py   (data/ has FRED CSVs fetched by curl; seed fixed)
Writes results.json and two PNG charts next to this file."""
import json, os, numpy as np, pandas as pd
from scipy.optimize import brentq
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__))
FACE, WAC, NET = 100e6, 0.06, 0.055
R = {}
# ---------- data ----------
def load(f):
    s = pd.read_csv(f"{H}/data/{f}.csv", index_col=0, parse_dates=True).iloc[:, 0]
    return pd.to_numeric(s, errors="coerce").dropna()
m, t10 = load("MORTGAGE30US"), load("DGS10")
M0, Y0 = m.iloc[-1] / 100, t10.iloc[-1] / 100
R["data"] = dict(mortgage_asof=str(m.index[-1].date()), mortgage30=M0, dgs10_asof=str(t10.index[-1].date()), dgs10=Y0,
                 mtg_minus_10y_spread_bp=(M0 - Y0) * 1e4, mortgage_hist_min=[str(m.idxmin().date()), float(m.min())],
                 mortgage_min_since2020=float(m["2020":].min()))
# ---------- prepayment model (assumptions) ----------
# CPR = min(age/30,1) * (turnover + refi_max*logistic(k*(incentive% - c))) * exp(-burn*cum_prepaid_fraction)
PAR = dict(turnover=0.06, refi_max=0.40, k=3.0, c=0.5, burn=3.0)
def smm(cpr): return 1 - (1 - cpr) ** (1 / 12)
def psa_cpr(age, speed): return min(age, 30) * 0.002 * speed / 100
def cashflows(T=360, wam=360, mode="none", psa=100, mrate=None, par=PAR, npaths=1):
    bal = np.full(npaths, FACE); cum = np.zeros(npaths); r = WAC / 12; age0 = 360 - wam
    I, S, P, C, B = [np.zeros((npaths, T)) for _ in range(5)]
    for t in range(T):
        n = wam - t
        if n <= 0: break
        age = age0 + t + 1
        pm = bal * r / (1 - (1 + r) ** -n); sp = np.where(n == 1, bal, pm - bal * r)
        if mode == "none": cpr = np.zeros(npaths)
        elif mode == "psa": cpr = np.full(npaths, psa_cpr(age, psa))
        else:
            inc = (WAC - mrate[:, t]) * 100
            refi = par["refi_max"] / (1 + np.exp(-par["k"] * (inc - par["c"])))
            cpr = min(age / 30, 1) * (par["turnover"] + refi) * np.exp(-par["burn"] * cum)
        pp = smm(cpr) * (bal - sp)
        I[:, t] = bal * NET / 12; S[:, t] = sp; P[:, t] = pp; C[:, t] = cpr; B[:, t] = bal
        if mode == "rate": cum += pp / FACE
        bal = bal - sp - pp
    return dict(int=I, sched=S, prepay=P, cpr=C, bal=B, cf=I + S + P)
def wal(cf): return (cf["sched"] + cf["prepay"]) @ (np.arange(1, cf["cf"].shape[1] + 1) / 12) / FACE
def price_static(cf, y, z): return float((cf["cf"][0] * np.exp(-(y + z) * np.arange(1, cf["cf"].shape[1] + 1) / 12)).sum() / FACE * 100)
def price_rate(y0, m0, shift, z, par=PAR):
    cf = cashflows(mode="rate", mrate=np.full((1, 360), m0 + shift), par=par); return price_static(cf, y0 + shift, z), cf
def dur_conv(f, d):
    p0, pm, pp = f(0), f(-d), f(d); return (pm - pp) / (2 * p0 * d), (pm + pp - 2 * p0) / (p0 * d * d), p0
# ---------- (1) verification + PSA tables ----------
a = cashflows(mode="none")
pmt0 = FACE * (WAC / 12) / (1 - (1 + WAC / 12) ** -360)
gross_int = (a["bal"] * WAC / 12).sum()
R["verify"] = dict(zero_CPR_total_principal=float(a["sched"].sum()), zero_CPR_prepay_total=float(a["prepay"].sum()),
                   level_payment_gross=float(pmt0), gross_pmt_x360_minus_int_minus_principal=float(pmt0 * 360 - gross_int - a["sched"].sum()))
tab = []
for wam in (360, 300):
    for sp in (0, 100, 150, 200, 300):
        c = cashflows(wam=wam, mode="psa" if sp else "none", psa=sp); pr = c["sched"] + c["prepay"]
        tab.append(dict(WAM=wam, PSA=sp, principal_total=float(pr.sum()), WAL=float(np.ravel(wal(c))[0]), first12_prin=float(pr[0, :12].sum()),
                        first12_int=float(c["int"][0, :12].sum()), CPR_month30=float(c["cpr"][0, 29]) if sp else 0.0))
R["psa_table"] = tab
R["verify"]["max_abs_principal_error_all_cases"] = max(abs(x["principal_total"] - FACE) for x in tab)
# ---------- (2) price vs shifts, duration/convexity ----------
BASES = {"market": (Y0, M0), "ATM": (Y0 - (M0 - WAC), WAC)}  # ATM: parallel move so mortgage rate = WAC
Z0 = 0.010  # assumed spread of pool over the (flat) Treasury curve
shifts = np.arange(-300, 301, 50) / 1e4
NOPP = cashflows(mode="none"); P150 = cashflows(mode="psa", psa=150)
def analysis(y0, m0):
    o = dict(shift_bp=(shifts * 1e4).tolist(), price_mbs=[], price_amort_noprepay=[], price_psa150=[], WAL=[], cpr_12m=[], cpr_60m=[])
    for s in shifts:
        p, cf = price_rate(y0, m0, s, Z0)
        o["price_mbs"].append(p); o["WAL"].append(float(np.ravel(wal(cf))[0])); o["cpr_12m"].append(float(cf["cpr"][0, :12].mean())); o["cpr_60m"].append(float(cf["cpr"][0, :60].mean()))
        o["price_amort_noprepay"].append(price_static(NOPP, y0 + s, Z0)); o["price_psa150"].append(price_static(P150, y0 + s, Z0))
    o["dur_conv"] = {}
    for d in (0.0025, 0.005):
        D, C, p0 = dur_conv(lambda s: price_rate(y0, m0, s, Z0)[0], d)
        D2, C2, _ = dur_conv(lambda s: price_static(NOPP, y0 + s, Z0), d)
        D3, C3, _ = dur_conv(lambda s: price_static(P150, y0 + s, Z0), d)
        o["dur_conv"][f"{int(d*1e4)}bp"] = dict(price0=p0, eff_dur_mbs=D, eff_conv_mbs=C, dur_noprepay=D2, conv_noprepay=C2, dur_psa150_fixed=D3, conv_psa150_fixed=C3)
    return o
R["analysis"] = {k: analysis(*v) for k, v in BASES.items()}
# ---------- (3a) parameter sensitivity of duration ----------
sens = []
for nm, vals in (("refi_max", (0.2, 0.4, 0.6)), ("k", (1.5, 3.0, 6.0)), ("burn", (0.0, 3.0, 6.0))):
    for v in vals:
        par = dict(PAR); par[nm] = v; row = dict(param=nm, value=v)
        for b, (y0, m0) in BASES.items():
            D, C, _ = dur_conv(lambda s: price_rate(y0, m0, s, Z0, par)[0], 0.005); row[f"{b}_dur"] = D; row[f"{b}_conv"] = C
        sens.append(row)
R["sensitivity"] = sens
# ---------- (3b) Monte Carlo OAS ----------
# Short rate r_t = x_t + phi_t; x = Vasicek/OU (a=0.10, sigma=1.0%) from 0; phi fitted so E[discount factor] equals the flat curve exactly (Hull-White style).
# Mortgage rate_t = m0 + x_t (mortgage-Treasury spread held constant, no basis risk).
NP, T, a_, sig, dt = 6000, 360, 0.10, 0.010, 1 / 12
def mc_paths(y0, seed=1):
    g = np.random.default_rng(seed); z = g.standard_normal((NP // 2, T)); z = np.vstack([z, -z])
    x = np.zeros((NP, T)); xp = np.zeros(NP); e = np.exp(-a_ * dt); sd = sig * np.sqrt((1 - e ** 2) / (2 * a_))
    for t in range(T): x[:, t] = xp; xp = xp * e + sd * z[:, t]
    D = np.ones(NP); DF = np.zeros((NP, T))
    for t in range(T):
        base = (D * np.exp(-x[:, t] * dt)).mean(); phi = np.log(base / np.exp(-y0 * (t + 1) * dt)) / dt
        D = D * np.exp(-(x[:, t] + phi) * dt); DF[:, t] = D
    return x, DF
def mc_price(y0, m0, z, par=PAR):
    x, DF = mc_paths(y0); cf = cashflows(mode="rate", mrate=m0 + x, par=par, npaths=NP)
    pv = (cf["cf"] * DF * np.exp(-z * np.arange(1, T + 1) * dt)).sum(1) / FACE * 100
    return pv.mean(), pv.std() / np.sqrt(NP), cf, x, DF
oas = {}
for b, (y0, m0) in BASES.items():
    Pmkt, _ = price_rate(y0, m0, 0, Z0)   # assumed market quote = price at a 100bp static spread
    z_oas = brentq(lambda z: mc_price(y0, m0, z)[0] - Pmkt, -0.03, 0.05, xtol=1e-6)
    pm, se, cf, x, DF = mc_price(y0, m0, z_oas)
    D, C, _ = dur_conv(lambda s: mc_price(y0 + s, m0 + s, z_oas)[0], 0.005)
    w = wal(cf)
    oas[b] = dict(assumed_market_price=Pmkt, static_spread_bp=Z0 * 1e4, OAS_bp=z_oas * 1e4, option_cost_bp=(Z0 - z_oas) * 1e4, mc_price_at_oas=pm, mc_stderr=se,
                  mc_eff_dur=D, mc_eff_conv=C, paths=NP, vasicek_a=a_, sigma=sig, mean_DF_10y_minus_flat=float(DF[:, 119].mean() - np.exp(-y0 * 10)),
                  mean_WAL=float(w.mean()), WAL_p5_p95=[float(np.percentile(w, 5)), float(np.percentile(w, 95))])
    if b == "ATM": XS = (x, cf)
R["oas"] = oas
# ---------- (4) empirical CPR vs rate change ----------
x, cf = XS; alive = cf["bal"] > 1e6; dx, yc = [], []
for t in range(12, 120, 6):
    msk = alive[:, t + 11]; dx.append(((x[:, t] - x[:, t - 12]) * 1e4)[msk]); yc.append(cf["cpr"][:, t:t + 12].mean(1)[msk] * 100)
dx, yc = np.concatenate(dx), np.concatenate(yc); sl, ic = np.polyfit(dx, yc, 1)
A = R["analysis"]["ATM"]; sh = np.array(A["shift_bp"]); c12 = np.array(A["cpr_12m"]) * 100; sel = np.abs(sh) <= 100
ch = (m - m.shift(52)).dropna() * 100
R["empirical"] = dict(mc_n_obs=int(len(dx)), mc_slope_CPRpct_per_100bp_rate_rise=float(sl * 100), mc_intercept=float(ic), mc_corr=float(np.corrcoef(dx, yc)[0, 1]),
                      static_ATM_slope_CPRpct_per_100bp_pm100=float(np.polyfit(sh[sel], c12[sel], 1)[0] * 100),
                      static_ATM_cpr12m_at_minus100=float(c12[list(sh).index(-100)]), static_ATM_cpr12m_at_0=float(c12[list(sh).index(0)]), static_ATM_cpr12m_at_plus100=float(c12[list(sh).index(100)]),
                      hist_52w_mortgage_change_bp_p5_p95=[float(ch.quantile(.05)), float(ch.quantile(.95))])
json.dump(R, open(f"{H}/results.json", "w"), indent=1, default=float)
# ---------- charts ----------
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for i, (b, ttl) in enumerate((("ATM", "At-the-money base (mortgage rate = 6.00%)"), ("market", f"Market base (mortgage rate = {M0*100:.2f}%)"))):
    A = R["analysis"][b]; s = A["shift_bp"]
    ax[i].plot(s, A["price_mbs"], color="#1f4e9c", lw=2.2, label="MBS, prepay re-modeled at each rate")
    ax[i].plot(s, A["price_amort_noprepay"], color="#c4622d", lw=2, ls="--", label="Non-prepayable amortizing bond")
    ax[i].plot(s, A["price_psa150"], color="#777", lw=1.5, ls=":", label="Fixed 150 PSA (ignores rates)")
    ax[i].set_title(ttl, fontsize=10); ax[i].set_xlabel("Parallel rate shift (bp)"); ax[i].set_ylabel("Price (% of par)"); ax[i].grid(alpha=.25)
ax[0].legend(fontsize=8, frameon=False); plt.tight_layout(); plt.savefig(f"{H}/chart_price_vs_rates.png", dpi=150); plt.close()
fig, ax = plt.subplots(figsize=(6, 4.2))
for b, col in (("ATM", "#1f4e9c"), ("market", "#c4622d")):
    ax.plot(R["analysis"][b]["shift_bp"], R["analysis"][b]["WAL"], color=col, lw=2, marker="o", ms=3, label=f"{b} base")
ax.set_xlabel("Parallel rate shift (bp)"); ax.set_ylabel("WAL (years)"); ax.set_title("WAL vs rates: extension when rates rise", fontsize=10)
ax.grid(alpha=.25); ax.legend(frameon=False); plt.tight_layout(); plt.savefig(f"{H}/chart_wal_vs_rates.png", dpi=150)
print(json.dumps({k: R[k] for k in ("data", "verify", "empirical", "oas")}, indent=1, default=float))
