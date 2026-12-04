"""
Full experimental pipeline for the article
"Physics-Informed Machine Learning for Rapid Sub-6 GHz 5G Patch Antenna Design".

Run:  python experiments/run_all.py
Outputs: results/*.csv, results/summary.json, figures/*.png
Every number reported in the paper is produced by this script (seed-controlled).
"""
from __future__ import annotations

import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import LeaveOneOut, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVR

warnings.filterwarnings("ignore")
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
import physics as ph  # noqa: E402

RES, FIG = os.path.join(ROOT, "results"), os.path.join(ROOT, "figures")
os.makedirs(RES, exist_ok=True)
os.makedirs(FIG, exist_ok=True)
SEED = 2026
SUMMARY: dict = {}


# ---------------------------------------------------------------------------
# 1. Synthetic dataset from the validated analytical model
# ---------------------------------------------------------------------------
def make_dataset(n=5000, seed=SEED):
    rng = np.random.default_rng(seed)
    rows = []
    while len(rows) < n:
        m = 2 * (n - len(rows))
        er = rng.uniform(2.2, 10.2, m)
        h = rng.uniform(0.5e-3, 3.2e-3, m)
        L = rng.uniform(5e-3, 50e-3, m)
        W = L * rng.uniform(0.8, 2.0, m)
        f = ph.resonant_frequency(W, L, h, er)
        ok = (h / (ph.C0 / f) <= 0.08) & (W / h > 2) & (f > 1e9) & (f < 12e9)
        for i in np.where(ok)[0]:
            rows.append((W[i], L[i], h[i], er[i], f[i]))
            if len(rows) == n:
                break
    df = pd.DataFrame(rows, columns=["W", "L", "h", "er", "f"])
    df["BW"] = ph.fractional_bandwidth(df.W.values, df.L.values, df.h.values, df.er.values, df.f.values)
    t0 = time.perf_counter()
    df["Rin"] = ph.edge_input_resistance(df.W.values, df.L.values, df.h.values, df.er.values, df.f.values)
    SUMMARY["physics_time_per_design_ms"] = (time.perf_counter() - t0) / n * 1e3
    return df


def raw_features(df):
    return np.column_stack([df.W * 1e3, df.L * 1e3, df.h * 1e3, df.er])


def phys_features(df):
    W, L, h, er = (df[c].values for c in ("W", "L", "h", "er"))
    return np.column_stack([
        W * 1e3, L * 1e3, h * 1e3, er,
        1.0 / (L * 1e3 * np.sqrt(er)),   # ideal-cavity frequency term
        np.log(er), h / L, W / h, np.log(L * 1e3),
    ])


def models():
    return {
        "Linear regression": make_pipeline(StandardScaler(), LinearRegression()),
        "Polynomial ridge (deg 3)": make_pipeline(StandardScaler(), PolynomialFeatures(3), Ridge(1e-3)),
        "k-NN (k=5)": make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=5, weights="distance")),
        "Random forest": RandomForestRegressor(n_estimators=300, n_jobs=-1, random_state=0),
        "Gradient boosting": HistGradientBoostingRegressor(max_iter=600, learning_rate=0.05, random_state=0),
        "SVR (RBF)": make_pipeline(StandardScaler(), SVR(C=10, epsilon=0.001, gamma="scale")),
        "MLP (64-64-64)": make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(64, 64, 64), max_iter=2000,
                                                                       early_stopping=True, random_state=0)),
    }


def metrics(y, p):
    return dict(MAE=mean_absolute_error(y, p), RMSE=float(np.sqrt(mean_squared_error(y, p))),
                MAPE=float(np.mean(np.abs((p - y) / y)) * 100), R2=r2_score(y, p))


# ---------------------------------------------------------------------------
# 2. Forward-model benchmark (raw vs physics-informed features)
# ---------------------------------------------------------------------------
def forward_benchmark(df, seeds=(0, 1, 2, 3, 4)):
    recs = []
    y_all = df.f.values / 1e9
    for feat_name, F in (("raw", raw_features(df)), ("physics-informed", phys_features(df))):
        for s in seeds:
            Xtr, Xte, ytr, yte = train_test_split(F, y_all, test_size=0.2, random_state=s)
            for name, m in models().items():
                t0 = time.perf_counter()
                m.fit(Xtr, np.log(ytr))
                fit_t = time.perf_counter() - t0
                t0 = time.perf_counter()
                p = np.exp(m.predict(Xte))
                pred_t = (time.perf_counter() - t0) / len(Xte) * 1e3
                recs.append(dict(features=feat_name, model=name, seed=s, fit_s=fit_t,
                                 pred_ms_per_design=pred_t, **metrics(yte, p)))
            # Gaussian process (subsampled training set because of O(n^3) cost)
            idx = np.random.default_rng(s).choice(len(Xtr), 1500, replace=False)
            sc = StandardScaler().fit(Xtr[idx])
            k = ConstantKernel() * RBF(np.ones(F.shape[1])) + WhiteKernel(1e-6)
            gp = GaussianProcessRegressor(k, normalize_y=True, random_state=0)
            t0 = time.perf_counter()
            gp.fit(sc.transform(Xtr[idx]), np.log(ytr[idx]))
            fit_t = time.perf_counter() - t0
            t0 = time.perf_counter()
            p = np.exp(gp.predict(sc.transform(Xte)))
            pred_t = (time.perf_counter() - t0) / len(Xte) * 1e3
            recs.append(dict(features=feat_name, model="Gaussian process (n=1500)", seed=s, fit_s=fit_t,
                             pred_ms_per_design=pred_t, **metrics(yte, p)))
            print(f"  forward: {feat_name} seed {s} done", flush=True)
    res = pd.DataFrame(recs)
    res.to_csv(os.path.join(RES, "forward_benchmark_raw.csv"), index=False)
    agg = res.groupby(["features", "model"]).agg(
        MAE_mean=("MAE", "mean"), MAE_std=("MAE", "std"), RMSE_mean=("RMSE", "mean"),
        MAPE_mean=("MAPE", "mean"), MAPE_std=("MAPE", "std"), R2_mean=("R2", "mean"),
        fit_s=("fit_s", "mean"), pred_ms=("pred_ms_per_design", "mean")).reset_index()
    agg.to_csv(os.path.join(RES, "forward_benchmark_summary.csv"), index=False)
    return agg


# ---------------------------------------------------------------------------
# 3. Multi-output surrogate (f, BW, Rin) with the best family
# ---------------------------------------------------------------------------
def multi_output(df):
    F = phys_features(df)
    out = {}
    for tgt, scale in (("f", 1e-9), ("BW", 100.0), ("Rin", 1.0)):
        y = df[tgt].values * scale
        Xtr, Xte, ytr, yte = train_test_split(F, y, test_size=0.2, random_state=0)
        m = HistGradientBoostingRegressor(max_iter=800, learning_rate=0.05, random_state=0)
        m.fit(Xtr, np.log(ytr))
        p = np.exp(m.predict(Xte))
        out[tgt] = metrics(yte, p)
        if tgt == "f":
            parity = (yte, p)
    pd.DataFrame(out).T.to_csv(os.path.join(RES, "multi_output_gbr.csv"))
    SUMMARY["multi_output"] = out
    return parity


# ---------------------------------------------------------------------------
# 4. Learning curves
# ---------------------------------------------------------------------------
def learning_curve(df):
    F, y = phys_features(df), df.f.values / 1e9
    Xtr0, Xte, ytr0, yte = train_test_split(F, y, test_size=0.2, random_state=0)
    sizes = [100, 250, 500, 1000, 2000, 4000]
    recs = []
    for n in sizes:
        for s in range(3):
            idx = np.random.default_rng(s).choice(len(Xtr0), n, replace=False)
            for name in ("Gradient boosting", "MLP (64-64-64)", "Polynomial ridge (deg 3)"):
                m = models()[name]
                m.fit(Xtr0[idx], np.log(ytr0[idx]))
                recs.append(dict(n=n, model=name, seed=s, MAPE=metrics(yte, np.exp(m.predict(Xte)))["MAPE"]))
    lc = pd.DataFrame(recs).groupby(["n", "model"]).MAPE.agg(["mean", "std"]).reset_index()
    lc.to_csv(os.path.join(RES, "learning_curve.csv"), index=False)
    return lc


# ---------------------------------------------------------------------------
# 5. Permutation importance (raw inputs, so it is interpretable)
# ---------------------------------------------------------------------------
def importance(df):
    F, y = raw_features(df), np.log(df.f.values / 1e9)
    Xtr, Xte, ytr, yte = train_test_split(F, y, test_size=0.2, random_state=0)
    m = HistGradientBoostingRegressor(max_iter=600, learning_rate=0.05, random_state=0).fit(Xtr, ytr)
    r = permutation_importance(m, Xte, yte, n_repeats=20, random_state=0)
    imp = pd.DataFrame(dict(feature=["W", "L", "h", "er"], mean=r.importances_mean, std=r.importances_std))
    imp.to_csv(os.path.join(RES, "permutation_importance.csv"), index=False)
    return imp


# ---------------------------------------------------------------------------
# 6. Hybrid physics + ML correction validated on REAL measured antennas (LOOCV)
# ---------------------------------------------------------------------------
def measured_validation():
    d = pd.read_csv(os.path.join(ROOT, "data", "measured_patches.csv"))
    W, L, h, er = d.W_cm.values / 100, d.L_cm.values / 100, d.h_cm.values / 100, d.er.values
    fm = d.f_measured_GHz.values
    ftl = ph.resonant_frequency(W, L, h, er) / 1e9
    # electrical thickness relative to the wavelength in the dielectric
    h_el = h / (ph.C0 / (ftl * 1e9) / np.sqrt(er))
    X = np.column_stack([h_el, W / L, er])
    ratio = fm / ftl
    preds = {"TL model only (Balanis/Hammerstad)": ftl}
    # (a) one-parameter physics-guided linear correction
    lin = np.empty_like(fm)
    gp_p = np.empty_like(fm)
    for tr, te in LeaveOneOut().split(X):
        r = LinearRegression().fit(X[tr, :1], ratio[tr])
        lin[te] = ftl[te] * r.predict(X[te, :1])
        sc = StandardScaler().fit(X[tr])
        k = ConstantKernel(1.0) * RBF([1.0, 1.0, 1.0], (1e-2, 1e2)) + WhiteKernel(1e-4, (1e-6, 1e-1))
        g = GaussianProcessRegressor(k, normalize_y=True, n_restarts_optimizer=5, random_state=0)
        g.fit(sc.transform(X[tr]), ratio[tr])
        gp_p[te] = ftl[te] * g.predict(sc.transform(X[te]))
    preds["Hybrid: TL x linear(h/lambda_d)"] = lin
    preds["Hybrid: TL x GP(h/lambda_d, W/L, er)"] = gp_p
    rec = {k: metrics(fm, v) for k, v in preds.items()}
    out = d.copy()
    out["h_over_lambda_d"] = h_el
    for k, v in preds.items():
        out[k] = v
    out.to_csv(os.path.join(RES, "measured_validation_predictions.csv"), index=False)
    pd.DataFrame(rec).T.to_csv(os.path.join(RES, "measured_validation_metrics.csv"))
    SUMMARY["measured_validation"] = rec
    # fit the linear correction on all data for later use in the 5G case study
    full = LinearRegression().fit(X[:, :1], ratio)
    SUMMARY["linear_correction"] = dict(intercept=float(full.intercept_), slope=float(full.coef_[0]))
    return out, preds, fm, h_el


# ---------------------------------------------------------------------------
# 7. Inverse design: target (f, BW) for given (er, h) -> (W, L)
# ---------------------------------------------------------------------------
def inverse_design(df, n_targets=150):
    F_in = np.column_stack([np.log(df.f / 1e9), np.log(df.BW * 100), df.er, df.h * 1e3])
    Y = np.column_stack([np.log(df.W * 1e3), np.log(df.L * 1e3)])
    idx_tr, idx_te = train_test_split(np.arange(len(df)), test_size=0.2, random_state=0)
    inv = make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(128, 128, 128), max_iter=3000,
                                                       early_stopping=True, random_state=0))
    inv.fit(F_in[idx_tr], Y[idx_tr])
    # forward surrogates for the optimiser (trained on training split only)
    tr = df.iloc[idx_tr]
    fwd_f = HistGradientBoostingRegressor(max_iter=800, learning_rate=0.05, random_state=0).fit(
        phys_features(tr), np.log(tr.f / 1e9))
    fwd_b = HistGradientBoostingRegressor(max_iter=800, learning_rate=0.05, random_state=0).fit(
        phys_features(tr), np.log(tr.BW * 100))

    def surrogate_design(f_t, bw_t, er, h, x0):
        def cost(x):                       # vectorised: x has shape (2, S)
            x = np.atleast_2d(x.T).T if x.ndim == 1 else x
            row = pd.DataFrame(dict(W=x[0] * 1e-3, L=x[1] * 1e-3, h=h, er=er))
            Fx = phys_features(row)
            pf = np.exp(fwd_f.predict(Fx))
            pb = np.exp(fwd_b.predict(Fx))
            return ((pf - f_t) / f_t) ** 2 + ((pb - bw_t) / bw_t) ** 2
        lo = np.clip(x0 * 0.6, 4, 100)
        hi = np.clip(x0 * 1.6, 5, 120)
        r = differential_evolution(cost, list(zip(lo, hi)), seed=0, maxiter=60, popsize=15, tol=1e-10,
                                   polish=False, vectorized=True, updating="deferred")
        return r.x

    te = df.iloc[idx_te].iloc[:n_targets]
    recs = []
    for i, (_, row) in enumerate(te.iterrows()):
        f_t, bw_t, er, h = row.f / 1e9, row.BW * 100, row.er, row.h
        # classical
        Wc, Lc = ph.classical_design(f_t * 1e9, er, h)
        # direct inverse network
        yi = np.exp(inv.predict(np.array([[np.log(f_t), np.log(bw_t), er, h * 1e3]]))[0])
        Wi, Li = yi * 1e-3
        # inverse network + surrogate-assisted refinement (seeded by the network)
        Ws, Ls = surrogate_design(f_t, bw_t, er, h, yi) * 1e-3
        for meth, (Wd, Ld) in (("Classical design equations", (Wc, Lc)),
                               ("Direct inverse MLP", (Wi, Li)),
                               ("Inverse MLP + surrogate-assisted DE", (Ws, Ls))):
            fv = ph.resonant_frequency(Wd, Ld, h, er) / 1e9
            bv = ph.fractional_bandwidth(Wd, Ld, h, er) * 100
            recs.append(dict(target=i, method=meth, f_err_pct=abs(fv - f_t) / f_t * 100,
                             bw_err_pct=abs(bv - bw_t) / bw_t * 100))
        if i % 50 == 0:
            print(f"  inverse target {i}", flush=True)
    r = pd.DataFrame(recs)
    r.to_csv(os.path.join(RES, "inverse_design_raw.csv"), index=False)
    agg = r.groupby("method").agg(f_err_mean=("f_err_pct", "mean"), f_err_median=("f_err_pct", "median"),
                                  f_err_p95=("f_err_pct", lambda s: s.quantile(0.95)),
                                  bw_err_mean=("bw_err_pct", "mean"), bw_err_median=("bw_err_pct", "median"),
                                  bw_err_p95=("bw_err_pct", lambda s: s.quantile(0.95))).reset_index()
    agg.to_csv(os.path.join(RES, "inverse_design_summary.csv"), index=False)
    return agg, r, inv, surrogate_design


# ---------------------------------------------------------------------------
# 8. 5G n78 (3.5 GHz) case study on substrates common in Kurdistan labs
# ---------------------------------------------------------------------------
def case_study_5g(inv, surrogate_design):
    corr = SUMMARY["linear_correction"]
    rows = []
    for sub, er, h in (("FR-4", 4.4, 1.6e-3), ("Rogers RO4003C", 3.55, 1.524e-3), ("Rogers RT/duroid 5880", 2.2, 1.575e-3)):
        f_t = 3.5
        Wc, Lc = ph.classical_design(f_t * 1e9, er, h)
        bw_c = ph.fractional_bandwidth(Wc, Lc, h, er) * 100
        bw_t = 1.15 * bw_c   # ask for 15 % more bandwidth than the textbook geometry gives
        yi = np.exp(inv.predict(np.array([[np.log(f_t), np.log(bw_t), er, h * 1e3]]))[0])
        Ws, Ls = surrogate_design(f_t, bw_t, er, h, yi) * 1e-3
        for meth, (Wd, Ld) in (("Classical", (Wc, Lc)), ("AI (inverse MLP + DE)", (Ws, Ls))):
            f = ph.resonant_frequency(Wd, Ld, h, er)
            bw = ph.fractional_bandwidth(Wd, Ld, h, er, f) * 100
            rin = ph.edge_input_resistance(Wd, Ld, h, er, f)[0]
            y0 = ph.inset_depth_for(50.0, rin, Ld)
            h_el = h / (ph.C0 / f / np.sqrt(er))
            f_corr = f / 1e9 * (corr["intercept"] + corr["slope"] * h_el)
            rows.append(dict(substrate=sub, er=er, h_mm=h * 1e3, method=meth, W_mm=Wd * 1e3, L_mm=Ld * 1e3,
                             f_TL_GHz=f / 1e9, f_hybrid_corrected_GHz=f_corr, BW_target_pct=bw_t,
                             BW_pct=bw, BW_MHz=bw / 100 * f / 1e6, Rin_edge_ohm=rin, inset_y0_mm=y0 * 1e3))
    cs = pd.DataFrame(rows)
    cs.to_csv(os.path.join(RES, "case_study_5g_n78.csv"), index=False)
    return cs


# ---------------------------------------------------------------------------
# 9. Figures
# ---------------------------------------------------------------------------
def figures(fwd, parity, lc, imp, meas, preds, fm, h_el, inv_raw):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.color": "#e5e5e5",
                         "grid.linewidth": 0.6, "savefig.dpi": 300})
    C = ["#2a6fdb", "#e0782b", "#2a9d6f", "#8a5cd1"]   # validated categorical order

    # Fig 2: model comparison
    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    order = fwd[fwd.features == "physics-informed"].sort_values("MAPE_mean").model.tolist()
    y = np.arange(len(order))
    for j, (feat, col) in enumerate((("raw", C[1]), ("physics-informed", C[0]))):
        s = fwd[fwd.features == feat].set_index("model").loc[order]
        ax.barh(y + (j - 0.5) * 0.38, s.MAPE_mean, 0.36, xerr=s.MAPE_std, color=col, label=f"{feat} features",
                error_kw=dict(lw=0.8, ecolor="#555"))
    ax.set_yticks(y, order)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlabel("Test MAPE of resonant frequency (%), log scale")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig2_model_comparison.png"))
    plt.close(fig)

    # Fig 3: parity
    yt, yp = parity
    fig, ax = plt.subplots(figsize=(3.6, 3.4))
    ax.scatter(yt, yp, s=6, color=C[0], alpha=0.5, lw=0)
    lim = [min(yt.min(), yp.min()), max(yt.max(), yp.max())]
    ax.plot(lim, lim, color="#333", lw=1)
    ax.set_xlabel("Analytical $f_r$ (GHz)")
    ax.set_ylabel("Surrogate $f_r$ (GHz)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig3_parity.png"))
    plt.close(fig)

    # Fig 4: learning curves
    fig, ax = plt.subplots(figsize=(4.8, 3.3))
    for col, (name, g) in zip(C, lc.groupby("model")):
        ax.errorbar(g.n, g["mean"], yerr=g["std"], color=col, lw=2, marker="o", ms=4, capsize=2, label=name)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Number of training designs")
    ax.set_ylabel("Test MAPE (%)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig4_learning_curve.png"))
    plt.close(fig)

    # Fig 5: measured validation
    fig, ax = plt.subplots(figsize=(4.8, 3.3))
    names = list(preds)
    for col, mk, nm in zip(C, ("o", "s", "^"), names):
        ax.scatter(h_el, (preds[nm] - fm) / fm * 100, s=30, color=col, marker=mk, label=nm,
                   edgecolor="white", lw=0.8)
    ax.axhline(0, color="#333", lw=0.8)
    ax.set_xlabel("Electrical thickness $h/\\lambda_d$")
    ax.set_ylabel("Error vs. measurement (%)")
    ax.legend(frameon=False, fontsize=7.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=1)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig5_measured_validation.png"))
    plt.close(fig)

    # Fig 6: inverse design errors
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 3.0), sharey=True)
    meths = ["Classical design equations", "Direct inverse MLP", "Inverse MLP + surrogate-assisted DE"]
    short = ["Classical", "Inverse MLP", "MLP + DE"]
    for ax, col_, ttl in zip(axs, ("f_err_pct", "bw_err_pct"), ("Resonant frequency", "Bandwidth")):
        data = [np.clip(inv_raw[inv_raw.method == m][col_].values, 1e-4, None) for m in meths]
        bp = ax.boxplot(data, vert=False, widths=0.5, patch_artist=True, showfliers=False)
        for p, c in zip(bp["boxes"], C):
            p.set_facecolor(c)
            p.set_alpha(0.75)
        ax.set_xscale("log")
        ax.set_title(ttl, fontsize=10)
        ax.set_xlabel("Absolute error (%)")
    axs[0].set_yticks([1, 2, 3], short)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig6_inverse_design.png"))
    plt.close(fig)

    # Fig 7: importance
    fig, ax = plt.subplots(figsize=(4.0, 2.4))
    s = imp.sort_values("mean")
    ax.barh(s.feature, s["mean"], xerr=s["std"], color=C[0])
    ax.set_xlabel("Permutation importance (drop in $R^2$)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig7_importance.png"))
    plt.close(fig)


def main():
    t_all = time.perf_counter()
    print("1. dataset")
    df = make_dataset()
    df.to_csv(os.path.join(RES, "synthetic_dataset.csv"), index=False)
    SUMMARY["dataset"] = dict(n=len(df), f_GHz=[df.f.min() / 1e9, df.f.max() / 1e9],
                              BW_pct=[df.BW.min() * 100, df.BW.max() * 100], Rin=[df.Rin.min(), df.Rin.max()])
    print("2. forward benchmark")
    fwd = forward_benchmark(df)
    print("3. multi-output")
    parity = multi_output(df)
    print("4. learning curve")
    lc = learning_curve(df)
    print("5. importance")
    imp = importance(df)
    print("6. measured validation")
    meas, preds, fm, h_el = measured_validation()
    print("7. inverse design")
    inv_agg, inv_raw, inv, sd = inverse_design(df)
    print("8. 5G case study")
    cs = case_study_5g(inv, sd)
    print("9. figures")
    figures(fwd, parity, lc, imp, meas, preds, fm, h_el, inv_raw)
    SUMMARY["runtime_s"] = time.perf_counter() - t_all
    with open(os.path.join(RES, "summary.json"), "w") as fh:
        json.dump(SUMMARY, fh, indent=2, default=float)
    pd.set_option("display.width", 200)
    print(fwd.round(4).to_string())
    print(inv_agg.round(4).to_string())
    print(cs.round(3).to_string())
    print(json.dumps(SUMMARY, indent=1, default=float))


if __name__ == "__main__":
    main()
