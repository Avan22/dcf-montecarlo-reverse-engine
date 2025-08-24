import argparse, os, math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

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
        eq = ev_mkt - net_debt
        we = max(eq, 0.0) / ev_mkt if ev_mkt != 0 else 0.7
        wd = 1.0 - we
    else:
        we, wd = 0.7, 0.3
    return we*coe + wd*cod, coe

def project_ev(row, sims=2000, seed=42):
    np.random.seed(seed)

    rev0 = row["revenue0"]
    years = int(row["years"])
    g0, gT = row["growth_start"], row["growth_end"]
    m0, mT = row["ebit_margin_start"], row["ebit_margin_end"]
    r0, rT = row["roic_start"], row["roic_end"]
    tax = row["tax_rate"]
    g_long = row["long_term_growth"]

    g_draw = triangular(row["growth_low"], row["growth_mode"], row["growth_high"], sims)
    m_draw = triangular(row["ebit_margin_low"], row["ebit_margin_mode"], row["ebit_margin_high"], sims)
    r_draw = triangular(row["roic_low"], row["roic_mode"], row["roic_high"], sims)

    w, coe = wacc(row)

    evs = np.zeros(sims)
    eqs = np.zeros(sims)
    pps = np.zeros(sims)

    for i in range(sims):
        g_path = np.linspace(g0, g_draw[i], years)
        m_path = np.linspace(m0, m_draw[i], years)
        r_path = np.linspace(r0, r_draw[i], years)

        rev = rev0
        pv = 0.0
        for t in range(1, years + 1):
            rev = rev * (1.0 + g_path[t-1])
            ebit = rev * m_path[t-1]
            nopat = ebit * (1.0 - tax)
            reinvest = 0.0
            if r_path[t-1] > 1e-6:
                reinvest = nopat * (g_path[t-1] / r_path[t-1])
            fcff = nopat - reinvest
            pv += fcff / ((1.0 + w) ** t)

        ebit_T = rev * m_path[-1]
        nopat_T = ebit_T * (1.0 - tax)
        if r_path[-1] > 1e-6:
            reinvest_T = nopat_T * (g_long / r_path[-1])
        else:
            reinvest_T = 0.0
        fcff_T = nopat_T - reinvest_T
        tv = fcff_T * (1.0 + g_long) / (w - g_long) if w > g_long else 0.0
        pv += tv / ((1.0 + w) ** years)

        evs[i] = pv

    net_debt = row["net_debt"]
    shares = row["shares_out"]
    eqs = evs - net_debt
    pps = np.where(shares > 0, eqs / shares, np.nan)

    return evs, eqs, pps, w, coe

def percentile_vec(a, p):
    return float(np.nanpercentile(a, p))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ticker", required=True)
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--input", default="data/input/sample_universe.csv")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    df = pd.read_csv(args.input)
    if args.ticker not in set(df["ticker"]):
        raise SystemExit(f"ticker {args.ticker} not found in {args.input}")

    row = df[df["ticker"] == args.ticker].iloc[0].to_dict()
    sims = int(row.get("sims", 2000))
    ev, eq, ps, wacc_v, coe_v = project_ev(row, sims=sims, seed=42)

    out_sims = os.path.join(args.out, f"{args.ticker}_sims.csv")
    pd.DataFrame({"EV": ev, "Equity": eq, "PricePerShare": ps}).to_csv(out_sims, index=False)

    fig, ax = plt.subplots(figsize=(8,5))
    ax.hist(ev, bins=40, edgecolor="white")
    ax.set_title("EV Distribution")
    ax.set_xlabel("Enterprise Value")
    ax.set_ylabel("Frequency")
    fig.tight_layout()
    out_hist = os.path.join(args.out, f"{args.ticker}_hist.png")
    fig.savefig(out_hist, dpi=160)
    plt.close(fig)

    p25_ev = percentile_vec(ev, 25); p50_ev = percentile_vec(ev, 50); p75_ev = percentile_vec(ev, 75)
    p25_eq = percentile_vec(eq, 25); p50_eq = percentile_vec(eq, 50); p75_eq = percentile_vec(eq, 75)
    p25_ps = percentile_vec(ps, 25); p50_ps = percentile_vec(ps, 50); p75_ps = percentile_vec(ps, 75)

    onepager = os.path.join(args.out, f"{args.ticker}_onepager.md")
    with open(onepager, "w") as f:
        f.write(f"# {args.ticker} — DCF Monte Carlo (clean)\n\n")
        f.write(f"**WACC**: {wacc_v:.2%}  •  **Cost of Equity**: {coe_v:.2%}\n\n")
        f.write("## Percentiles (25/50/75)\n\n")
        f.write("| metric | p25 | p50 | p75 |\n|---|---:|---:|---:|\n")
        f.write(f"| EV | {p25_ev:,.2f} | {p50_ev:,.2f} | {p75_ev:,.2f} |\n")
        f.write(f"| Equity | {p25_eq:,.2f} | {p50_eq:,.2f} | {p75_eq:,.2f} |\n")
        f.write(f"| Price/Share | {p25_ps:,.2f} | {p50_ps:,.2f} | {p75_ps:,.2f} |\n\n")
        f.write(f"Histogram: `{os.path.basename(out_hist)}`\n")

    base_ev = float(np.nanmean(ev))
    summary = pd.DataFrame([{
        "ticker": args.ticker,
        "base_ev": base_ev,
        "wacc": wacc_v,
        "coe": coe_v,
        "p25_ev": p25_ev,
        "p50_ev": p50_ev,
        "p75_ev": p75_ev,
        "sims_path": out_sims,
        "report_path": onepager
    }])
    summary.to_csv(os.path.join(args.out, "summary.csv"), index=False)

if __name__ == "__main__":
    main()