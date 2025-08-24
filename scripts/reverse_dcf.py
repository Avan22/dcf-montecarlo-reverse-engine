import argparse, os, numpy as np, pandas as pd

def triangular(low, mode, high, n):
    return np.random.triangular(low, mode, high, size=n)

def wacc(row):
    rf   = row["rf"]
    beta = row["beta"]
    erp  = row["erp"]
    sp   = row["size_premium"]
    coe  = rf + beta * erp + sp
    cod  = row["cost_of_debt"] * (1.0 - row["tax_rate"])
    ev_mkt = row.get("market_ev", np.nan)
    net_debt = row.get("net_debt", 0.0)
    if not np.isnan(ev_mkt) and ev_mkt != 0:
        eq  = ev_mkt - net_debt
        we  = max(eq, 0.0) / ev_mkt if ev_mkt != 0 else 0.7
        wd  = 1.0 - we
    else:
        we, wd = 0.7, 0.3
    return we*coe + wd*cod, coe

def project_ev(row, sims=1200, seed=42):
    np.random.seed(seed)
    rev0   = row["revenue0"]
    years  = int(row["years"])
    g0, gT = row["growth_start"], row["growth_end"]
    m0, mT = row["ebit_margin_start"], row["ebit_margin_end"]
    r0, rT = row["roic_start"], row["roic_end"]
    tax    = row["tax_rate"]
    glong  = row["long_term_growth"]

    g_draw = triangular(row["growth_low"], row["growth_mode"], row["growth_high"], sims)
    m_draw = triangular(row["ebit_margin_low"], row["ebit_margin_mode"], row["ebit_margin_high"], sims)
    r_draw = triangular(row["roic_low"], row["roic_mode"], row["roic_high"], sims)

    w, coe = wacc(row)
    evs = np.zeros(sims)

    for i in range(sims):
        g_path = np.linspace(g0, g_draw[i], years)
        m_path = np.linspace(m0, m_draw[i], years)
        r_path = np.linspace(r0, r_draw[i], years)
        rev = rev0
        pv = 0.0
        for t in range(1, years + 1):
            rev  *= (1.0 + g_path[t-1])
            ebit  = rev * m_path[t-1]
            nopat = ebit * (1.0 - tax)
            reinv = nopat * (g_path[t-1] / r_path[t-1]) if r_path[t-1] > 1e-6 else 0.0
            fcff  = nopat - reinv
            pv   += fcff / ((1.0 + w) ** t)
        ebit_T   = rev * m_path[-1]
        nopat_T  = ebit_T * (1.0 - tax)
        reinv_T  = nopat_T * (glong / r_path[-1]) if r_path[-1] > 1e-6 else 0.0
        fcff_T   = nopat_T - reinv_T
        tv       = fcff_T * (1.0 + glong) / (w - glong) if w > glong else 0.0
        pv      += tv / ((1.0 + w) ** years)
        evs[i]   = pv

    net_debt = row["net_debt"]
    shares   = row["shares_out"]
    eq       = evs - net_debt
    ps       = np.where(shares > 0, eq / shares, np.nan)
    return float(np.nanmean(evs)), float(np.nanmean(eq)), float(np.nanmean(ps))

DEFAULT_BOUNDS = {
    "growth_end":       (0.00, 0.25),
    "ebit_margin_end":  (0.06, 0.16),
    "roic_end":         (0.12, 0.24),
    "long_term_growth": (0.01, 0.03),
}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ticker", required=True)
    p.add_argument("--solve", required=True,
                   choices=["growth_end","ebit_margin_end","roic_end","long_term_growth"])
    p.add_argument("--target_ev", type=float)
    p.add_argument("--target_price", type=float)
    p.add_argument("--input", default="data/input/sample_universe.csv")
    p.add_argument("--out", default="outputs")
    p.add_argument("--bounds", default=None, help="lo,hi (e.g., -0.10,0.35)")
    p.add_argument("--open", action="store_true")
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)
    df = pd.read_csv(args.input)
    row = df[df["ticker"] == args.ticker].iloc[0].to_dict()

    if args.bounds:
        lo, hi = [float(x) for x in args.bounds.split(",")]
    else:
        lo, hi = DEFAULT_BOUNDS[args.solve]

    grid = np.linspace(lo, hi, 61)
    best_val, best_err = None, 1e9
    best_ev, best_eq, best_ps = None, None, None

    for v in grid:
        row_try = dict(row)
        row_try[args.solve] = v
        ev_mean, eq_mean, ps_mean = project_ev(row_try, sims=800, seed=42)
        if args.target_ev is not None:
            err = abs(ev_mean - args.target_ev)
        elif args.target_price is not None:
            err = abs(ps_mean - args.target_price)
        else:
            raise SystemExit("Provide --target_ev or --target_price")
        if err < best_err:
            best_err, best_val = err, v
            best_ev, best_eq, best_ps = ev_mean, eq_mean, ps_mean

    out = pd.DataFrame([{
        "ticker": args.ticker,
        "solve": args.solve,
        "implied_value": best_val,
        "fit_ev": best_ev,
        "fit_equity": best_eq,
        "fit_price_per_share": best_ps,
        "target_from": "ev" if args.target_ev is not None else "price",
        "target_ev": args.target_ev if args.target_ev is not None else (
            best_ev if np.isnan(best_ps) else (best_eq + row["net_debt"])
        )
    }])
    out_path = os.path.join(args.out, f"{args.ticker}_reverse.csv")
    out.to_csv(out_path, index=False)

    if args.open:
        try:
            os.system(f"open {out_path}")
        except Exception:
            pass

if __name__ == "__main__":
    main()