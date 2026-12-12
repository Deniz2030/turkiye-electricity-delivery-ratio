#!/bin/bash
# Reproduces all results of the article (about 60 min on 2 CPU cores). Python 3.11+, numpy, pandas, scikit-learn,
# statsmodels, tensorflow/keras, matplotlib.
set -e; cd "$(dirname "$0")"
python3 code/build_dataset.py source_extracts/teias_production_side_1975_2022.csv source_extracts/tedas2023_table6.csv source_extracts/worldbank_wdi_TUR.csv data
python3 - <<'X'
import pandas as pd
d = pd.read_csv('data/electricity_dataset.csv'); d[d.Years >= 1980].to_csv('data/electricity_dataset_from1980.csv', index=False)
EC, EP = 'Net Consumption (MWh)', 'Gross Production (MWh)'; sec = [c for c in d.columns if c.startswith('EC- ')]
for tag, s in [('lo', -0.019), ('hi', 0.019)]:   # shift R in 1976-1979 by -/+1.9 percentage points
    x = d.copy(); m = x.Years.between(1976, 1979); new = x.loc[m, EC] + s * x.loc[m, EP]; f = new / x.loc[m, EC]
    x.loc[m, sec] = x.loc[m, sec].mul(f, axis=0); x.loc[m, EC] = new
    x['NetConsumptionOverGrossProduction'] = x[EC] / x[EP]; x.to_csv(f'data/electricity_dataset_pert_{tag}.csv', index=False)
X
python3 code/arima_forecast.py data/electricity_dataset.csv data/actuals_official_2023_2025.csv results/arima
for t in "electricity_dataset:ratio" "electricity_dataset_pert_lo:ratio_lo" "electricity_dataset_pert_hi:ratio_hi" "electricity_dataset_from1980:ratio_1980"; do
  python3 code/ratio_pipeline.py data/${t%%:*}.csv data/scenario results/arima results/${t##*:} 10; done
python3 code/rolling_orders.py data/electricity_dataset.csv results/ratio/rolling_orders.json
python3 code/rolling_orders.py data/electricity_dataset_from1980.csv results/ratio_1980/rolling_orders.json
python3 code/ratio_figs_tables.py data/electricity_dataset.csv results figures results/tables.json results/robustness.json
python3 code/flowchart.py figures
python3 - <<'X'
import json
r = json.load(open('results/robustness.json'))
r['ro_orders'] = {'base': json.load(open('results/ratio/rolling_orders.json')), 's1980': json.load(open('results/ratio_1980/rolling_orders.json'))}
json.dump(r, open('results/robustness.json', 'w'), indent=1)
X
python3 code/train_save_models.py data/electricity_dataset.csv models R
python3 code/make_plan_inputs.py data/electricity_dataset.csv whatif/plan_inputs.csv
python3 code/make_examples.py whatif/plan_inputs.csv whatif
python3 code/what_if.py models whatif/plan_inputs.csv - results/whatif/out_plan.csv
for e in coal_plateau akkuyu_current akkuyu_late gdp_ovp; do
  python3 code/what_if.py models whatif/plan_inputs.csv whatif/example_$e.csv results/whatif/out_$e.csv; done
python3 code/loss_levers.py models whatif/plan_inputs.csv data/electricity_dataset.csv results/whatif/loss_levers.json
python3 code/balance_decomposition.py data/teias_balance_1993_2024.csv data/electricity_dataset.csv figures results/attribution/balance.json
python3 code/loss_attribution.py models data/electricity_dataset.csv whatif/plan_inputs.csv results/attribution/loss_attribution.json
python3 code/plan_gap.py models data/electricity_dataset.csv whatif/plan_inputs.csv data/actual_inputs_2023_2025.csv data/actuals_official_2023_2025.csv results/attribution/plan_gap.json
python3 code/lr_extrapolation.py data/electricity_dataset.csv data/scenario/scenario_2023_2035.csv results/attribution/lr_extrapolation.json
python3 code/coherence_scenarios.py data/teias_balance_1993_2024.csv results/ratio/forecast_R_2023_2035.csv results/scenarios/coherence.json
python3 code/coherence_flowchart.py figures
