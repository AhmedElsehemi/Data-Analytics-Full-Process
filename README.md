# Advanced Data Analytics Studio

A single-file, interactive **and** scriptable analytics pipeline for tabular data:

`load -> clean -> profile -> engineer features -> statistics -> leakage scan -> anomalies -> modelling -> segmentation -> charts -> report`

Point it at a CSV, Excel, JSON, Parquet or SQLite file (or a ZIP of them) and it produces a self-contained HTML report,
tables, charts and saved models. It never changes data silently: every cleaning action is logged, ambiguous cases are
flagged, and risky situations (target leakage, class imbalance, drift between files) are called out in plain language.

## Features

| Stage | What it does |
|---|---|
| **Loading** | CSV/TSV/TXT (auto encoding + delimiter), `.gz/.bz2/.xz`, ZIP (one or many members), Excel (multi-sheet), JSON / JSON-Lines (nested JSON flattened), Parquet, Feather, SQLite (table or `SELECT`). Multiple files can be stacked or key-merged. |
| **Cleaning** | Messy numbers (`$1,234.56`, `1.234,56`, `(123)`, `12%`), dates detected from content with day/month order inferred from the data, yes/no columns, spelling variants (`Male`/`male `), missing-value tokens, duplicates, infinities. Leading-zero codes (ZIP) are kept as text. |
| **Features** | Calendar + cyclical date features, text statistics, auto-generated ratios / products / logs / group means, **scored on training rows only against a label-permutation noise ceiling**; optional Featuretools engine; safe user-defined expressions (no `eval`). |
| **Statistics** | Right test per variable type, effect sizes, FDR-corrected p-values, mutual information, VIF, Cramer's V, informative-missingness, drift between files, time trends. |
| **Leakage scan** | Flags (and excludes) predictors that explain the target almost perfectly. |
| **Modelling** | Baseline, linear, Random Forest, Extra Trees, HistGradientBoosting (+ LightGBM / XGBoost if installed); stratified / group / chronological CV; hold-out bootstrap CIs; out-of-fold threshold tuning; permutation importance; optional random search. |
| **Unsupervised** | Anomalies by three methods with reasons; clusters with profiles. |
| **Output** | `analytics_report.html` (self-contained), Markdown report, CSV tables, PNG charts, joblib models, `run_config.json` for reproducibility. |

## Install

```bash
git clone https://github.com/<you>/advanced-data-analytics.git
cd advanced-data-analytics
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -r requirements-optional.txt                # optional: parquet/feather, LightGBM, Featuretools, Gemini
```

Requires Python 3.10+ (developed and tested on 3.12; pandas 2.2 and 3.0, scikit-learn 1.5 and 1.9).

## Usage

Interactive wizard (prompts for files, target, id column, ...):

```bash
python advanced_data_analytics.py
```

Headless and reproducible:

```bash
# try the bundled demo (semicolon CSV, cp1252, money strings, dd/mm/yyyy dates, a planted leaky column)
python advanced_data_analytics.py examples/churn_demo_eu.csv -t churn --id-col customer_id -o results --yes

python advanced_data_analytics.py data.csv -t price --task regression --tune --yes
python advanced_data_analytics.py sales.xlsx -t revenue --time-col order_date --yes          # chronological split
python advanced_data_analytics.py a.csv b.csv -t y --combine merge --merge-key 'a.csv=id,b.csv=customer_id' --yes
python advanced_data_analytics.py data.zip --zip-member 'train*.csv' -t y --yes
```

Open `results/analytics_report.html` first. See [`docs/sample_report.html`](docs/sample_report.html) for an example.

## Options

| Option | Meaning |
|---|---|
| `inputs` | files, folders or glob patterns (ZIPs are opened) |
| `-o, --output` | output folder (default `./analysis_results`) |
| `-t, --target` | target column (enables supervised analysis) |
| `--id-col`, `--time-col`, `--group-col` | identifier (excluded), date column (chronological split), group column (no group in both train and test) |
| `--task {auto,classification,regression,none}` | override task detection |
| `--yes` | never prompt (headless) |
| `--fast` | fewer trees / repeats, skip heavy diagnostics |
| `--tune` | randomized hyper-parameter search on the best model |
| `--feature-engine {native,featuretools,none}`, `--max-auto-features N`, `--feature "name = expr"` | feature engineering controls |
| `--test-size`, `--cv-folds`, `--seed` | evaluation settings (validated: `0 < test-size < 1`, `cv-folds >= 2`) |
| `--contamination` | expected anomaly share, in `(0, 0.5]` |
| `--max-missing PCT` | exclude predictors with more missing values |
| `--combine {auto,concat,merge}`, `--merge-key`, `--merge-how` | multi-file strategy |
| `--zip-member PATTERN` | choose files inside ZIP archives |
| `--decimal {auto,dot,comma}`, `--date-order {auto,dayfirst,monthfirst}` | resolve ambiguous numbers / dates |
| `--normalize-names`, `--keep-leaky`, `--csv-safe` | snake_case headers; keep suspected-leaky columns; neutralise spreadsheet formulas in data exports |
| `--sqlite-table`, `--sheet` | choose table / query or Excel sheet |
| `--gemini` | optional executive summary (needs `GEMINI_API_KEY`; only aggregated results are sent) |

## Output layout

```
results/
  analytics_report.html  analytics_report.md  run_config.json  analytics_pipeline.log
  tables/   cleaning_log.json, data_profile.csv, target_associations.csv, model_comparison.csv, feature_audit.csv, ...
  charts/   *.png
  models/   best_model_train_only.joblib, best_model_all_labelled_rows.joblib, model_card.json
  data/     cleaned_dataset.csv, final_analytics_dataset.csv
```

## Design principles

- **No silent changes.** Cleaning is logged; ambiguous numbers/dates and fallbacks are flagged in the console and the report.
- **Leakage-aware.** Preprocessing is fitted inside CV folds; engineered features and group aggregates are learned from training rows only (past-only for chronological splits); a leakage scan runs before modelling.
- **Honest evaluation.** Models are selected on cross-validation, the hold-out set is only scored; confidence intervals and a baseline are reported.
- **Fail soft.** Each stage runs in isolation; a failure is logged and the rest of the run continues.
- **Safe by default.** Custom feature expressions use a small AST evaluator (no `eval`, size-limited); ZIP extraction blocks path traversal; HTML output is escaped; output tables are protected against spreadsheet formula injection.

## Testing

```bash
pip install -r requirements-dev.txt
pytest tests -q                 # unit + format tests + fuzz smoke (about 5 minutes)
pytest tests -q -m slow         # full option / integrity / interactive suite (about 25 minutes on one core)
python tests/t_fuzz.py 52 0     # 52 randomised hostile datasets
```

Results of the last full run are in [`docs/TEST_REPORT.md`](docs/TEST_REPORT.md).

## Limitations

Statistics on the full dataset are exploratory by design. Not tested: Windows/macOS, legacy `.xls`, XGBoost, datasets above ~1M rows.
The Featuretools engine is incompatible with pandas 3 (a library issue); the script falls back to its built-in engine and says so.

## License

MIT, see [LICENSE](LICENSE).
