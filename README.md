# Ratio of net electricity consumption to gross production in Türkiye: data, code and trained models (1975–2035)

Data, code and trained models of the article

> Coskun Deniz, Seymur Quliyev. *Network losses and the coherence of electricity supply and demand forecasts in the Turkish power system to 2035*. Manuscript under review, 2026.

**If you use the dataset, the code or the trained models, please cite the article above** (see also `CITATION.cff`;
the full reference will be added here on publication).

Code: MIT licence (`LICENSE`). Data, results, trained models and figures: CC BY 4.0 (`LICENSE-DATA`).

## Contents
- `data/` annual dataset 1975-2022 (`electricity_dataset.csv`), per-cell source codes (`provenance.csv`), official 2023-2025
  values, and the 2023-2035 input scenario (`data/scenario/scenario_2023_2035.csv`; capacity, production and
  generation mix from the Turkiye National Energy Plan, GDP from its implied growth rates, population and trade from
  their 2012-2022 growth, as described in Section 3.3 of the article)
- `source_extracts/`, `verification/` as in the table below
- `code/` all scripts; `run_all.sh` reproduces every result
- `results/` outputs of the base run (ratio), the two perturbation runs (ratio_lo, ratio_hi) and the 1980-2022 run (ratio_1980);
  `results/tables.json` and `results/robustness.json` hold the accuracy and robustness numbers of the article, and
  `results/attribution/` and `results/scenarios/` those of Sections 2 and 4.2-4.6
- `figures/` figures of the article

## Sources of the data
| Variable(s) | Years | Source |
|---|---|---|
| Installed capacity, gross production, generation by source | 1975-2022 | TEIAS electricity statistics (www.teias.gov.tr); the 1975-1980 gross production totals agree with the TEIAS figures tabulated by Sekerci Oztura H, Polat S, EMO Bilimsel Dergi 2020 (YEKSEM 2019 special issue) 49-58, Tables 1 and 3 |
| Net consumption, total and five consumer groups | 1980-2022 | TEDAS, 2023 Yili Turkiye Elektrik Dagitim Sektor Raporu (May 2024), Table 6, p. 15 - values as published |
| Net consumption | 1975 | TEIAS, as listed in Sekerci Oztura & Polat (2020), Table 1 (13,491.7 GWh) |
| Net consumption | 1976-1979 | ESTIMATE: TEIAS gross demand (same article, Table 3) x net/gross-demand ratio interpolated linearly between 1975 (0.858) and 1980 (0.829) |
| Consumer groups | 1975-1979 | ESTIMATE: totals split with the 1980 TEDAS shares |
| Population (SP.POP.TOTL), GDP constant 2015 US$ (NY.GDP.MKTP.KD), merchandise imports/exports current US$ (TM.VAL.MRCH.CD.WT, TX.VAL.MRCH.CD.WT) | 1975-2022 | World Bank, World Development Indicators (last updated 11 Nov 2026); GDP and trade in million US$ |
| Official 2023-2025 values (ex-post check) | 2023-2025 | TEDAS 2024 and 2025 sector reports; MENR announcements (see the article) |
| Balance: gross production, own use, imports, transmission and distribution losses, exports, net consumption (`data/teias_balance_1993_2024.csv`) | 1993-2024 | TEIAS statistics 2022, table 57 (1993-2022); TEDAS 2025 sector report, Table 5 (2023-2024; own use as residual) |
| Realised inputs for the plan-versus-outcome analysis (`data/actual_inputs_2023_2025.csv`) | 2023-2025 | TEIAS annual statistics 2023-2025, Graph III.I (generation by source); World Bank WDI (GDP, trade, population) |

Every cell of `data/electricity_dataset.csv` has a source code in `data/provenance.csv`
(TEIAS, TEDAS_Table6, ESTIMATE_gross_demand_x_interpolated_ratio, ESTIMATE_1980_TEDAS_share, WorldBank_WDI, DERIVED).
In total 4 of 48 net-consumption values and 25 of 240 consumer-group values are estimates.
`data/electricity_dataset.csv` is rebuilt exactly by `code/build_dataset.py` from the files in `source_extracts/`. The column names of `source_extracts/tedas2023_table6.csv` are English renderings of the column codes used when transcribing the TEDAŞ table (YIL = year, MESKEN = residential, KOY = village, TICARET_KAMU = commerce_public, SANAYI = industry, TARIMSAL = agriculture, AYDINLATMA = lighting, TOPLAM = total).

Cross-checks (`verification/`): installed capacity against TEIAS capacity tables; gross production and generation
by source against the TEIAS balance in Sekerci Oztura & Polat (2020), the Our World in Data energy dataset
(github.com/owid/energy-data, 1985-2017) and the official 2022 breakdown (7th State of the Environment Report of
Turkiye, Table 16); World Bank series against the World Bank database. No discrepancy beyond rounding or documented
differences of definition was found.

## Notes
- R = net consumption / gross production. The 2023 and 2024 official ratios used in the ex-post check are
  289,371.7 / 331,148.9 GWh and 308,673.9 / 354,570.2 GWh (TEDAS sector reports).
- The decomposition of R (Table 1 and Fig. 1b of the article) is computed by `balance_decomposition.py` from
  `data/teias_balance_1993_2024.csv`; the components close to the published net consumption within 0.01 GWh.
- `loss_attribution.py` computes exact derivatives of the trained models (automatic differentiation through the
  scalers), local effects on own use + losses + net exports, and integrated-gradient attributions along the observed
  2012-2022 and planned 2022-2035 input paths (Section 4.4; Online Resource 1, Table S1). `plan_gap.py` attributes the change of R between
  the plan-path inputs and the realised 2023-2025 inputs (Section 4.5; Online Resource 1, Table S2), with 2025 gross production both as
  announced by MENR (362,992 GWh) and as the sum of the TEIAS 2025 table by source.
- `lr_extrapolation.py` splits the 2022-2035 rise of the LR forecast into input terms and repeats it for a 1975-2012 fit
  (Section 4.2; output in `results/attribution/`).
- `coherence_scenarios.py` computes the distribution losses implied by the 2035 forecasts and the effect of lower
  losses on energy and peak load (Section 4.6, Eqs. 6 and 7, Tables 5 and 6; output in `results/scenarios/`);
  `coherence_flowchart.py` draws Fig. 6.
- ANN results are means over 10 seeds (5 in the rolling-origin runs); minor differences can occur across TensorFlow
  versions and hardware.
- What-if use: the trained models of R are in `models/R`; edit inputs as described below. `loss_levers.py` gives the
  one-at-a-time sensitivity of R and of own use plus losses, and the correlations with R.

## What-if forecasts with the trained models
The trained models are in `models/` (LR and ten ANN seeds per model; trained on 1975-2022). The plan-based input path
2023-2035 is `whatif/plan_inputs.csv` (generation by source in TWh). To see the forecasts under other assumptions,
write a small CSV with the values you want to change, e.g. `my_case.csv`:

    year,variable,value
    2029,Gross Production (MWh),420000000
    2029,Coal (TWh),110

and run

    python3 code/what_if.py models whatif/plan_inputs.csv my_case.csv my_result.csv

The script prints the forecasts of the R models for 2023-2035 within seconds; without a change file (`-`) it
reproduces the forecasts of the article. `whatif/example_*.csv` are the three examples of Section 4.4 of the article.

