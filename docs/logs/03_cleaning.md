# Decisions log: cleaning (03_cleaning.ipynb)

Generated 2026-12-26 by `03_cleaning.ipynb`. Raw file `EGX_FD_EDA_dataset.csv` (MD5 `fd4b3690d91a93f1f9d89ce86dc6bb9f`) was not modified.

## Switch settings (supervisor-approved decisions)

- `P1_INTEREST_RULE` = **True**
- `P2_EXCLUDE_FIRMS` = **True**
- `P3_MACRO_MINIMAL` = **True**
- `P4_DROP_DE` = **True**

## Steps

| Step | Rule | Counts affected |
|---|---|---|
| A1 month_end_f | Blank month_end filled from the same firm's nearest later year, then nearest earlier year. | 146 blanks filled, 0 left; HELI 2020 = 6 (June); 236 non-December rows. |
| A2 blank debt | debt and int_exp both blank -> debt = 0, flag debt_set_zero; only debt blank -> left blank (debt/TA median-filled inside each window). | 119 rows set to 0; 31 rows left blank. |
| A3 odd-length periods | Months between consecutive period_end dates; flows (revenue, EBIT, EBITDA, int_exp, pretax) x 12/months where not 12; flag period_adjusted. | HELI 2022 (18 months, x 0.667, train) and CFGH 2024 (11 months, x 1.091, test_2025). FD_t unchanged (EBIT and interest scaled by the same factor). |
| A4 EGP/USD 2020 | EGPUSD 2020 = World Bank PA.NUS.FCRF 2020 annual average (15.7592). Source: https://api.worldbank.org/v2/country/EGY/indicator/PA.NUS.FCRF?date=2020:2025&format=json  (live) | 147 rows (all of 2020) filled; MVETL recomputed for the 2020 USD rows in A5. |
| A4 GDP 2024 | RealGDP_growth 2024 replaced with World Bank NY.GDP.MKTP.KD.ZG (2.399). Source: https://api.worldbank.org/v2/country/EGY/indicator/NY.GDP.MKTP.KD.ZG?date=2020:2025&format=json  (live) | Dataset value 2.4; not a feature while P3_MACRO_MINIMAL = True. |
| A5 recompute ratios | All ratios rebuilt from raw items (formulas in notebook A5); Z2 uncapped, yardstick only. | 12 cells differ from the CSV, all explained by A3/A4 (0 unexpected). neg_equity = 1 in 36 rows. |
| B1 main label | FD_t = 1 if int_exp > 0 and EBIT < int_exp (blank interest = none). P1: EPPK 2022, EPPK 2024, RTVC 2022, PRCL 2021 set to 1 (interest blank but reported in adjacent years with comparable debt, pretax < EBIT), flag interest_rule_applied. | FD_t = 1 in 170 rows before P1, 174 after. |
| B2 FD_next / new_distress / split | FD_next = FD_t of the same firm in year t+1 (blank if no such row); new_distress = FD_next where FD_t = 0; split rebuilt from year. | Positives per split (CSV -> rebuilt): train 78->80, test_2024 23->24, test_2025 23->23; new distress: train 23->22, test_2024 11->11, test_2025 11->11. |
| B3 robustness labels | FD_robust_debtloss = FD_t OR (debt > 1, EBIT < 0, int_exp blank); FD_ebitda = int_exp > 0 and EBITDA < int_exp; FD_bench = (EBITDA < interest in t and t-1 AND mcap fell in t and t-1) OR (EBIT < 0 in t and t-1), blank interest = 0, three-valued logic; each with a *_next version. | Positives per split (train / test_2024 / test_2025): FD_next 80/24/23; FD_robust_debtloss_next 99/27/28; FD_ebitda_next 63/18/18; FD_bench_next 88/23/24 (blank 3/0/0). |
| C1 exclude firms | P2: drop ELSH, IDRE, ACAP, BONY (no CA/CL/TL). | 19 rows dropped; positives lost: train 0, test_2024 0, test_2025 0. |
| C2 exits | Rows with blank FD_next kept in clean_base with in_model_sample = 0, not modelled; pre-2025 ones listed in exits_to_check.csv. | 172 rows not modelled (16 pre-2025 exits in 15 firms). |
| C3 sector map | sector_map.csv created/merged; sector merged into the data where filled. | 166 firms listed; 949 rows have a sector. |
| D1 feature sets | HUY_SET = ['WCTA', 'RETA', 'EBITTA', '(TA-TL)/TL', 'lnMcap', 'debt/TA', 'neg_equity']; BENCH_SET = ['WCTA', 'RETA', 'EBITTA', 'MVETL', 'SalesTA', 'lnMcap']; MACRO = ['COVID', 'CPI_infl']. | Z2 kept uncapped as yardstick, not a feature. |

## Fitted inside each window (training rows only, `prep.prepare_window`)

- (a) `was_missing` flag for each feature with any blank in train or test; a flag identical in the training rows to an earlier one is dropped (first kept): W1: {'MVETL_was_missing': 'lnMcap_was_missing'}; W2: {'MVETL_was_missing': 'lnMcap_was_missing'};
- (b) blanks filled with the training median (including `debt/TA` where only debt is blank);
- (c) continuous features capped at the 1st/99th percentiles of the observed training values (not `COVID`, not 0/1 flags, not macro variables, which are the same for every firm in a year); Z2 never capped;
- (d) log1p on MVETL and SalesTA after capping;
- (e) StandardScaler fitted on training rows and stored (applied only for LR/SVM/MLP);
- (f) class weight = negatives / positives in training.

| Window | Train years | Train rows | Train positives | Train new distress | Test year | Test rows | Test positives | Test new distress | Class weight |
|---|---|---|---|---|---|---|---|---|---|
| W1 | 2020-2022 | 459 | 80 | 22 | 2023 | 162 | 24 | 11 | 4.7375 |
| W2 | 2020-2023 | 621 | 104 | 33 | 2024 | 156 | 23 | 11 | 4.9712 |

## Data facts recorded

- 6 USD-reporting firms (CFGH, EGSA, GPPL, MOIL, NDRL, SPHT), not 7.
- 146 blank `month_end` values (133 in 2020) filled into `month_end_f` from the same firm's nearest year; 236 non-December rows in the raw 968.
- CFGH switched from January to December year-ends (FY2024 = 11 months); HELI switched from June to December (FY2022 = 18 months).
- `year` is the financial year: January–March year-ends are counted in the previous year (e.g. CFGH's year ending Jan 2022 = 2021).
- PRCL's year ends in June: FY2021 = July 2020 to June 2021.
- ICFC and MBEG have no market value in any year (check whether they were listed during the window).
- GSSC has no retained earnings in any year, so RETA and Z2 are always missing for it.
- Revenue is blank in some years only (possible real gaps) for CCRS, COPR, CRST, EPCO, GMCI, ISMA, MMAT, NEDA, NHPS, ROTO.
- ALCN and ODIN transition rows were excluded earlier (non-12-month periods).
- Kept after the EGX sector check: EFIH, FWRY, OIH, ACAP, ICID, GMCI. Excluded as non-bank financial services: VLMR, RAYA, CCAP, AMIA, ODIN, AIHC, AFDI, KWIN.
- The benchmark label (`FD_bench`) treats blank interest as 0, the same as the main label (`FD_t`).
- EGPUSD for 2021–2025 in the dataset are year-end rates; the 2020 fill is the World Bank annual average (15.7592). The 2020 rate was stable, so the difference from a year-end figure is negligible (see A4).
- The dataset's GDP figures differ from the World Bank because Egypt reports GDP by fiscal year (July–June); GDP is not a model input.
- Macro values are matched by the `year` label (decision 8); test-year inflation, policy rate and EGP/USD lie above the training range.
