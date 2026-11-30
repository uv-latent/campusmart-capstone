# Target definition: `is_high_value_next_30d`

The prediction cutoff is **2026-06-30** and the outcome window ends **2026-07-30**.

A customer is labelled `1` when their total order spend in the outcome window is at or above the 82nd percentile of all customers' outcome spend. Otherwise the label is `0`. The exact threshold is stored in `reports/target_metadata.json`.

## Leakage boundary

Features are computed from orders on or before the cutoff date only. The following fields are known only after the cutoff and must never be model inputs:

- `outcome_orders`
- `outcome_spend`
- `future_order_flag` (deliberate leakage trap added for the ethics audit)

The pipeline excludes all three. `future_order_flag` remains in the engineered CSV solely to demonstrate the leakage check performed by `src/viz/ethics_checks.py`.
