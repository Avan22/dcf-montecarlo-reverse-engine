#  DCF/reverse DCF Engine (CSV-only, auto-histogram, percentile table)

## Layout
```
dcf_clean/
  data/input/sample_universe.csv   # edit this
  scripts/run_valuation.py         # runner
  outputs/                         # results here
  requirements.txt
```

## Quick start
```bash
cd dcf_clean
python3 -m pip install -r requirements.txt
python3 scripts/run_valuation.py --ticker PTRN --out outputs
```

- Generates:
  - `outputs/PTRN_sims.csv` (Monte Carlo results)
  - `outputs/PTRN_hist.png` (Histogram auto-created)
  - `outputs/PTRN_onepager.md` (Percentile table + summary)
  - `outputs/summary.csv` (run summary table)
```

### Input columns (single row per ticker)
- revenue0 (same units throughout), years
- growth_start, growth_end (linear path)
- ebit_margin_start, ebit_margin_end
- roic_start, roic_end
- tax_rate, rf, beta, erp, size_premium, cost_of_debt
- long_term_growth, net_debt, shares_out, market_ev
- sims (1000–5000 recommended)
- Triangular distribution bounds for sims: growth_low/mode/high, ebit_margin_low/mode/high, roic_low/mode/high
