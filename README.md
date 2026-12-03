# Smart Cities energy analysis — MSc thesis MIS24011

**Smart Cities: Machine Learning on Building Simulation Data for Energy Policy Decision Support**<br>
*Έξυπνες πόλεις: μηχανική μάθηση σε δεδομένα προσομοίωσης κτιρίων για την υποστήριξη αποφάσεων ενεργειακής πολιτικής*

MSc thesis, MSc in Information Systems, University of Macedonia (2026)<br>
Author: Aristotelis Zygouris · Supervisor: Konstantinos Tarabanis

**Interactive dashboard (online):** https://mis24011-cell.github.io/smartcities-energy-mis24011/dashboard/ (English and Greek)

📖 *Ελληνικό κείμενο: [δείτε παρακάτω](#ελληνική-έκδοση)*

## Summary

Reproducible Python pipeline of the thesis. It uses **5,000 individual buildings** from NREL ResStock 2024 R2 and ComStock 2023 R2 (600 residential and 400 commercial buildings in Houston 2A, Atlanta 3A, Baltimore 4A, Chicago 5A and Denver 5B; 43.8 M hourly records; weather AMY2018).

The pipeline covers:

- **Hourly forecasting** with persistence, seasonal naive, Ridge, Random Forest and XGBoost (per-building scaling; Denver held out of training).
- **Statistical significance** of model differences (cluster bootstrap by building and Diebold–Mariano test).
- **Climate scenarios** (IPCC AR6, SSP2-4.5 and SSP5-8.5) through a separate weather model.
- **Diversity factor** of the electricity and gas loads, **CO₂ per m²**, and a grid-decarbonisation what-if.
- **Household energy burden** by income quartile.
- A **composite E+S index** (emissions and energy poverty) with weight sensitivity.
- An **interactive decision-support dashboard** (a single HTML file).

Every number and figure of the thesis is produced by these scripts.

### Selected results

The skill score is 1 − RMSE of the model / RMSE of the persistence baseline (previous hour). Values are taken from the dashboard data.

| Model | Test cities (2A–5A) | Denver 5B (held out) |
|---|---|---|
| Ridge Regression | 0.119 | 0.082 |
| Random Forest | 0.263 | 0.185 |
| XGBoost | **0.382** | 0.153 |

- On the test cities XGBoost is clearly better (non-overlapping 95 % bootstrap intervals). In Denver the intervals of XGBoost and Random Forest overlap (p = 0.13), and all models still beat persistence.
- The electricity diversity factor of the city stock ranges from 2.11 (Houston) to 2.57 (Denver). A factor of 2.11 means that the aggregate peak is 53 % smaller than the sum of the individual peaks.
- The median energy burden of the poorest quartile (Q1) ranges from 5.8 % of income (Denver) to 19.9 % (Baltimore).

## Repository contents

| Folder | Contents |
|---|---|
| `v2/` | Analysis code (steps 00a–10), `config.py` (all external values with their sources), `common.py` |
| `v2/extra/` | The two maps of Figure 4.13 (cities and IECC climate zones) |
| `data/individual_final/` | Catalogue of the 5,000 sample buildings (`metadata.parquet`) and the hourly AMY2018 weather of the five counties (`weather.parquet`) |
| `results/tables/` | All result tables (CSV) of the final run, which feed the thesis text |
| `results/figures/` | The figures of the thesis |
| `results/data_checks/` | Data-quality checks (`diagnostics.txt`), counts (`data_summary.json`) and the comparison with NREL annual totals (`annual_check.csv`) |
| `dashboard/` | The interactive dashboard, a single HTML file that opens in any browser |

The hourly building data (several GB) are **not** included. Step `00a` downloads them from NREL's public OEDI repository (Amazon S3, no account needed) for exactly the same 5,000 buildings.

## Installation

Python ≥ 3.10.

```bash
pip install -r requirements.txt
```

On Windows with Anaconda: `v2\INSTALL_PACKAGES.bat`.

## Running the pipeline

Run all steps **from the repository root**, because paths are relative (`data/`, `outputs_v2/`).

```bash
# Windows
v2\RUN_ALL.bat
# Linux / macOS
bash v2/run_all.sh
```

Each step writes a log to `outputs_v2/log_<step>.txt` and stops the run if a check fails. A full run takes about 4–5 hours on a modern computer, mostly for downloading the data and training the models.

| Step | What it does | Thesis section (version v6) | Main output |
|---|---|---|---|
| `00a_REDOWNLOAD_v3` | Downloads the 5,000 buildings from NREL, 15-min → hourly ("interval end" convention) | §3.2 | `data/individual_final/buildings_v3.parquet` |
| `00b_REPAIR_DATA` | Unique building ID, floor area in m², weather alignment, stock weights, 13 quality checks | §3.3 | `data/v2/*`, `diagnostics.txt` |
| `00c_VERIFY_ANNUAL` | Compares hourly sums with NREL annual totals | §3.3.6 | `annual_check.csv` |
| `01_FEATURES_v2` | 19 features without same-hour information, per-building lags, train / validation / test split | §3.4–3.5 | `ml_features_v2.parquet` |
| `02_ML_v2` | Persistence, Seasonal Naive, Ridge, Random Forest, XGBoost (Optuna on the validation set, per-building scaling) | §3.7–3.8, §4.2–4.4 | `table_4_4*`, models |
| `02c_SEASONAL_BY_TYPE_v2` | Skill by season and building type | §4.4.3 | `table_4_4d` |
| `03_CLIMATE_v2` | Weather model without lags, IPCC AR6 scenarios (SSP2-4.5, SSP5-8.5) | §3.10.1, §5.1 | `table_5_0*`, `table_5_1` |
| `04_ENERGY_BURDEN_v2` | Household energy burden (all fuels, EIA SEDS 2018 prices) | §3.9.5, §5.2 | `table_5_3*` |
| `05_EDA_v2` | Exploratory analysis: tables and figures of §4.1 and Chapter 3 | §3.1–3.6, §4.1 | `table_3_*`, `fig_3_*` |
| `06_ESG_DF_DECARB_v2` | Diversity factor, composite E+S index, grid scenarios | §3.9, §4.5.2, §4.6, §5.1.3 | `table_4_5`, `table_4_6*`, `table_5_2` |
| `07_FIGURES_v2` | Figures of Chapters 4–5 from the tables | Ch. 4–5 | `fig_4_*`, `fig_5_*` |
| `08_SIGNIFICANCE_v2` | Statistical significance: cluster bootstrap by building, Diebold–Mariano test | §3.8.2, §4.3.4 | `table_4_4e/f/g`, `fig_4_2b` |
| `09_DASHBOARD_v2` | Interactive dashboard (one HTML file) | §6.2.2, Appendix A | `dashboard_standalone.html` |
| `10_SUPPLEMENT_v2` | Supplementary computations of the text (per-m² profiles, errors by city, Q1 households, index under grid scenarios) | §4.3.2, §4.3.6, §4.5.1, §5.2.1, §5.4.1 | `suppl_*` |
| `11_REVISION_v2` | Revision checks (21/10/2026): A DF by fuel, B strict chronological split, C Random Forest tuning, D weather model without month, E chronological without month, F tuned RF forecast. Run: `python v2/11_REVISION_v2.py A` (etc.) | §3.4, §4.3.4–4.3.5, §4.5, §5.1.2 | `outputs_v2/revision/rev_*` |
| `12_REVISION_FIGURES_v2` | Revision tables and figures: A electricity / gas DF, B rMAE by building, C Q1 burden sensitivity, D significance of tuned RF | §4.3.4, §4.5.2, §5.2.1 | `rev_table_*`, `fig_4_4/4_5` |

The maps of Figure 3.19 are optional: `python v2/extra/map_cities.py` and `python v2/extra/map_zones.py` (they require `basemap`, `shapely`, `eeweather`).

## Reproducibility

- Every external value (eGRID2018 and EPA emission factors, EIA energy prices, IPCC ΔT, burden thresholds) is defined **once** in `config.py`, with its source.
- Fixed seed (42) for all random choices; 30 Optuna trials per model.
- Every table and figure is generated from the result files; no number is typed by hand.
- The results of the final run are in `results/` (revision results in `results/revision/`). A new run writes to `outputs_v2/`, so that it can be compared.

## Data and licences

- **Data:** NREL, *End-Use Load Profiles for the U.S. Building Stock* — ResStock 2024 Release 2 and ComStock 2023 Release 2, Open Energy Data Initiative (OEDI), freely available under the NREL ResStock and ComStock licences (see the [Registry of Open Data on AWS](https://registry.opendata.aws/nrel-pds-building-stock/)). The files in `data/individual_final/` are an extract of these data (metadata and weather of the 5,000 sample buildings).
- **Climate-zone boundaries** (map only): `eeweather` package (OpenEEmeter, Apache-2.0).
- **Code:** MIT licence (`LICENSE` file).

## Citation

Zygouris, A. (2026), *Smart Cities: Machine Learning on Building Simulation Data for Energy Policy Decision Support*, MSc thesis, MSc in Information Systems, University of Macedonia, Thessaloniki. See also `CITATION.cff`.

---

## Ελληνική έκδοση

**Έξυπνες πόλεις: μηχανική μάθηση σε δεδομένα προσομοίωσης κτιρίων για την υποστήριξη αποφάσεων ενεργειακής πολιτικής**<br>
*Smart Cities: Machine Learning on Building Simulation Data for Energy Policy Decision Support*

Διπλωματική εργασία — ΔΠΜΣ στα Πληροφοριακά Συστήματα, Πανεπιστήμιο Μακεδονίας (2026)<br>
Συγγραφέας: Αριστοτέλης Ζυγούρης · Επιβλέπων: Κωνσταντίνος Ταραμπάνης

**Διαδραστική κονσόλα (online):** https://mis24011-cell.github.io/smartcities-energy-mis24011/dashboard/

> **English summary.** Reproducible Python pipeline of the thesis. It uses 5,000 individual buildings from NREL ResStock 2024 R2 and ComStock 2023 R2 (600 residential + 400 commercial in Houston 2A, Atlanta 3A, Baltimore 4A, Chicago 5A and Denver 5B; 43.8 M hourly records, weather AMY2018). It covers hourly forecasting (persistence, seasonal naive, Ridge, Random Forest, XGBoost with per-building scaling; Denver held out), statistical significance (cluster bootstrap and Diebold–Mariano), IPCC AR6 climate scenarios through a separate weather model, the diversity factor, CO₂ per m² and grid-decarbonisation what-if, household energy burden, a composite E+S index with weight sensitivity, and an interactive dashboard. Every number and figure of the thesis is produced by these scripts.

---

## Τι περιέχει

| Φάκελος | Περιεχόμενο |
|---|---|
| `v2/` | Ο κώδικας της ανάλυσης (βήματα 00a–10), `config.py` (όλες οι εξωτερικές τιμές με την πηγή τους), `common.py` |
| `v2/extra/` | Οι δύο χάρτες του Διαγράμματος 4.13 (πόλεις, κλιματικές ζώνες IECC) |
| `data/individual_final/` | Ο κατάλογος των 5.000 κτιρίων του δείγματος (`metadata.parquet`) και ο ωριαίος καιρός AMY2018 των πέντε κομητειών (`weather.parquet`) |
| `results/tables/` | Όλοι οι πίνακες αποτελεσμάτων (CSV) της τελικής εκτέλεσης, που τροφοδοτούν το κείμενο |
| `results/figures/` | Τα διαγράμματα της εργασίας |
| `results/data_checks/` | Οι έλεγχοι ποιότητας (`diagnostics.txt`), τα πλήθη (`data_summary.json`) και η σύγκριση με τα ετήσια σύνολα της NREL (`annual_check.csv`) |
| `dashboard/` | Η διαδραστική κονσόλα (`ΚΟΝΣΟΛΑ_dashboard.html`) — ανοίγει με διπλό κλικ σε οποιονδήποτε φυλλομετρητή |

Τα ωριαία δεδομένα των κτιρίων (μερικά GB) **δεν** περιλαμβάνονται. Κατεβαίνουν από το δημόσιο αποθετήριο OEDI της NREL (Amazon S3, χωρίς λογαριασμό) με το βήμα 00a, για ακριβώς τα ίδια 5.000 κτίρια.

## Εγκατάσταση

Python ≥ 3.10.

```bash
pip install -r requirements.txt
```

Σε Windows με Anaconda: `v2\INSTALL_PACKAGES.bat`.

## Εκτέλεση

Όλα τα βήματα εκτελούνται **από τον κεντρικό φάκελο του repository**, γιατί οι διαδρομές είναι σχετικές (`data/`, `outputs_v2/`).

```bash
# Windows
v2\RUN_ALL.bat
# Linux / macOS
bash v2/run_all.sh
```

Κάθε βήμα γράφει log στο `outputs_v2/log_<βήμα>.txt` και σταματά την εκτέλεση αν αποτύχει κάποιος έλεγχος. Η πλήρης εκτέλεση διαρκεί περίπου 4–5 ώρες σε σύγχρονο υπολογιστή, κυρίως για τη λήψη των δεδομένων και την εκπαίδευση των μοντέλων.

| Βήμα | Τι κάνει | Ενότητα της εργασίας (έκδοση v6) | Κύρια έξοδος |
|---|---|---|---|
| `00a_REDOWNLOAD_v3` | Λήψη των 5.000 κτιρίων από τη NREL, 15λεπτα → ωριαία (σύμβαση «τέλος διαστήματος») | §3.2 | `data/individual_final/buildings_v3.parquet` |
| `00b_REPAIR_DATA` | Μοναδικός κωδικός κτιρίου, εμβαδόν σε m², ευθυγράμμιση καιρού, βάρη αποθέματος, 13 έλεγχοι ποιότητας | §3.3 | `data/v2/*`, `diagnostics.txt` |
| `00c_VERIFY_ANNUAL` | Σύγκριση των ωριαίων αθροισμάτων με τα ετήσια σύνολα της NREL | §3.3.6 | `annual_check.csv` |
| `01_FEATURES_v2` | 19 μεταβλητές χωρίς πληροφορία της ίδιας ώρας, υστερήσεις ανά κτίριο, διαχωρισμός εκπαίδευσης / επικύρωσης / ελέγχου | §3.4–3.5 | `ml_features_v2.parquet` |
| `02_ML_v2` | Persistence, Seasonal Naive, Ridge, Random Forest, XGBoost (Optuna στο σύνολο επικύρωσης, κλιμάκωση ανά κτίριο) | §3.7–3.8, §4.2–4.4 | `table_4_4*`, μοντέλα |
| `02c_SEASONAL_BY_TYPE_v2` | Skill ανά εποχή και τύπο κτιρίου | §4.4.3 | `table_4_4d` |
| `03_CLIMATE_v2` | Μοντέλο καιρού χωρίς υστερήσεις, σενάρια IPCC AR6 (SSP2-4.5, SSP5-8.5) | §3.10.1, §5.1 | `table_5_0*`, `table_5_1` |
| `04_ENERGY_BURDEN_v2` | Ενεργειακή επιβάρυνση νοικοκυριών (όλα τα καύσιμα, τιμές EIA SEDS 2018) | §3.9.5, §5.2 | `table_5_3*` |
| `05_EDA_v2` | Διερευνητική ανάλυση: πίνακες και διαγράμματα της §4.1 και του Κεφ. 3 | §3.1–3.6, §4.1 | `table_3_*`, `fig_3_*` |
| `06_ESG_DF_DECARB_v2` | Συντελεστής ετεροχρονισμού, σύνθετος δείκτης E+S, σενάρια δικτύου | §3.9, §4.5.2, §4.6, §5.1.3 | `table_4_5`, `table_4_6*`, `table_5_2` |
| `07_FIGURES_v2` | Διαγράμματα των Κεφ. 4–5 από τους πίνακες | Κεφ. 4–5 | `fig_4_*`, `fig_5_*` |
| `08_SIGNIFICANCE_v2` | Στατιστική σημαντικότητα: bootstrap ανά κτίριο, έλεγχος Diebold–Mariano | §3.8.2, §4.3.4 | `table_4_4e/f/g`, `fig_4_2b` |
| `09_DASHBOARD_v2` | Διαδραστική κονσόλα (ένα αρχείο HTML) | §6.2.2, Παράρτημα Α | `dashboard_standalone.html` |
| `10_SUPPLEMENT_v2` | Συμπληρωματικοί υπολογισμοί του κειμένου (προφίλ ανά m², σφάλματα ανά πόλη, νοικοκυριά Q1, δείκτης υπό σενάρια δικτύου) | §4.3.2, §4.3.6, §4.5.1, §5.2.1, §5.4.1 | `suppl_*` |
| `11_REVISION_v2` | Έλεγχοι της αναθεώρησης (21/10/2026): A DF ανά καύσιμο, B αυστηρά χρονολογικός διαχωρισμός, C ρύθμιση Random Forest, D μοντέλο καιρού χωρίς μήνα, E χρονολογικός χωρίς μήνα, F πρόβλεψη ρυθμισμένου RF. Εκτέλεση: `python v2/11_REVISION_v2.py A` (κ.λπ.) | §3.4, §4.3.4–4.3.5, §4.5, §5.1.2 | `outputs_v2/revision/rev_*` |
| `12_REVISION_FIGURES_v2` | Πίνακες και διαγράμματα της αναθεώρησης: A DF ηλεκτρισμού / αερίου, B rMAE ανά κτίριο, C ευαισθησία επιβάρυνσης Q1, D σημαντικότητα ρυθμισμένου RF | §4.3.4, §4.5.2, §5.2.1 | `rev_table_*`, `fig_4_4/4_5` |

Οι χάρτες του Διαγράμματος 3.19 (προαιρετικά): `python v2/extra/map_cities.py` και `python v2/extra/map_zones.py` (απαιτούν `basemap`, `shapely`, `eeweather`).

## Αναπαραγωγιμότητα

- Κάθε εξωτερική τιμή (συντελεστές εκπομπών eGRID2018 και EPA, τιμές ενέργειας EIA, ΔT του IPCC, κατώφλια επιβάρυνσης) ορίζεται **μία φορά** στο `config.py`, με την πηγή της.
- Σταθερό seed (42) σε όλες τις τυχαίες επιλογές· 30 δοκιμές Optuna ανά μοντέλο.
- Κάθε πίνακας και διάγραμμα παράγεται από τα αρχεία αποτελεσμάτων· κανένας αριθμός δεν πληκτρολογείται με το χέρι.
- Τα αποτελέσματα της τελικής εκτέλεσης βρίσκονται στον φάκελο `results/` (της αναθεώρησης στο `results/revision/`). Νέα εκτέλεση γράφει στο `outputs_v2/`, ώστε να μπορεί να συγκριθεί.

## Δεδομένα και άδειες

- **Δεδομένα:** NREL, *End-Use Load Profiles for the U.S. Building Stock* — ResStock 2024 Release 2 και ComStock 2023 Release 2, Open Energy Data Initiative (OEDI), ελεύθερα διαθέσιμα υπό τις άδειες ResStock και ComStock της NREL (βλ. [Registry of Open Data on AWS](https://registry.opendata.aws/nrel-pds-building-stock/)). Τα αρχεία του φακέλου `data/individual_final/` είναι απόσπασμα αυτών των δεδομένων (μεταδεδομένα και καιρός των 5.000 κτιρίων του δείγματος).
- **Όρια κλιματικών ζωνών** (μόνο για τον χάρτη): πακέτο `eeweather` (OpenEEmeter, Apache-2.0).
- **Κώδικας:** άδεια MIT (αρχείο `LICENSE`).

## Παραπομπή

Ζυγούρης, Α. (2026), *Εφαρμογή μεθόδων μηχανικής μάθησης σε δεδομένα μοντέλων προσομοίωσης κτιρίων για την ανάλυση της ενεργειακής κατανάλωσης σε έξυπνες πόλεις: κλιματικά σενάρια, δείκτες ESG και υποστήριξη αποφάσεων*, Διπλωματική εργασία, ΔΠΜΣ στα Πληροφοριακά Συστήματα, Πανεπιστήμιο Μακεδονίας, Θεσσαλονίκη. Βλ. επίσης `CITATION.cff`.
