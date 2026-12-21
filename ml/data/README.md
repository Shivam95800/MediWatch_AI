# ml/data – Open-Access Dataset Documentation

> **Disclaimer:** Educational/research prototype. Not a medical device. Not for clinical use.

All raw, interim, and processed data payloads in this folder are **gitignored**. Never commit downloaded datasets or derived patient-level tables to Git.

## 1. Selected Datasets (Verified Open Access — No Credentialed Access)

### A. PhysioNet/CinC Challenge 2012 (v1.0.0) – Set A
- **Role:** Primary cohort for **(1) outcome/mortality-risk prediction** (Logistic Regression + XGBoost in Phase 5) and **(2) sequential LSTM temporal analysis** (Phase 7, using the exact same patient-level split).
- **Source URL:** https://physionet.org/content/challenge-2012/1.0.0/
- **Access Policy:** **Open Access** (no credentialed approval or DUA vetting required).
- **License:** **Open Data Commons Attribution License v1.0 (ODC-By v1.0)**.
- **Size:** 12,000 adult ICU stays ≥ 48h across Sets A/B/C. We use **Set A (4,000 labeled stays)** + `Outcomes-a.txt` (~15 MB compressed download).
- **Features Used:**
  - Static: `RecordID`, `Age`, `Gender`, `ICUType` (plus `Height`, `Weight` recorded in EDA; `-1` denotes missing).
  - Serving-aligned vitals: `HR`, `RespRate`, `Temp`, `NISysABP`/`SysABP`, `NIDiasABP`/`DiasABP`, `MAP`, and `SaO2` (mapped with explicit caveat).
  - Label: `In-hospital_death` (`0` = survived, `1` = died in hospital).
- **Known Limitations:**
  - High missingness and irregular sampling intervals across the first 48 hours.
  - `SaO2` is intermittent arterial blood-gas saturation rather than continuous pulse oximetry `SpO2`.
  - US adult ICU cohort (not general ward, pediatric, or outpatient).
  - Strong distribution mismatch vs. MediWatch's synthetic real-time simulator stream.
- **Required Citations:**
  - Silva, I., Moody, G., Scott, D. J., Celi, L. A., & Mark, R. G. (2012). *Predicting In-Hospital Mortality of Patients in ICU: The PhysioNet/Computing in Cardiology Challenge 2012*. Computing in Cardiology, 39, 245–248.
  - Goldberger, A. L., et al. (2000). *PhysioBank, PhysioToolkit, and PhysioNet: Components of a new research resource for complex physiologic signals*. Circulation, 101(23), e215–e220.

### B. eICU Collaborative Research Database Demo (v2.0.1)
- **Role:** Primary source for **unsupervised anomaly detection (Isolation Forest, Phase 6)** using continuous 5-minute bedside vitals, and optional secondary temporal validation.
- **Source URL:** https://physionet.org/content/eicu-crd-demo/
- **Access Policy:** **Open Access** (no credentialing required).
- **License:** **Open Data Commons Open Database License v1.0 (ODbL v1.0)** — attribution required; share-alike applies if redistributing an adapted database (we never redistribute raw or derived DBs).
- **Size:** ~130 MB gzipped CSV / SQLite; **> 2,500 ICU unit stays** across 20 US hospitals (2014–2015).
- **Files Used:** `patient.csv.gz`, `vitalPeriodic.csv.gz`, `vitalAperiodic.csv.gz`.
- **Features Used:** `patientunitstayid`, `uniquepid`, `hospitaldischargestatus`, `heartrate`, `respiration`, `sao2`, `temperature`, `systemicsystolic`, `systemicdiastolic`, `systemicmean`, and non-invasive BP fallbacks.
- **Known Limitations:**
  - Demo subset (~1.2% of full eICU-CRD); limited hospital diversity and subgroup counts.
  - Variable missingness and unit-level charting artifacts.
  - Historical US ICU data (2014–2015), not modern general-ward monitoring.
- **Required Citation:**
  - Pollard, T. J., Johnson, A. E. W., Raffa, J. D., Celi, L. A., Mark, R. G., & Badawi, O. (2018). *The eICU Collaborative Research Database, a freely available multi-center database for critical care research*. Scientific Data, 5, 180178. https://doi.org/10.1038/sdata.2018.178

## 2. Downloading Data (Phase 4)
Run from the repo root (requires internet access):
```powershell
python ml/src/data/download.py --dataset all
```
Or inspect URLs without downloading:
```powershell
python ml/src/data/download.py --dataset all --dry-run
```
Verify SHA-256 checksums recorded in `ml/data/raw/checksums.json`:
```powershell
python ml/src/data/download.py --verify-only
```
If PhysioNet throttles automated downloads, manually download the files listed above into:
- `ml/data/raw/challenge2012/` (`set-a.tar.gz` extracted to `set-a/`, plus `Outcomes-a.txt`)
- `ml/data/raw/eicu_demo/` (`patient.csv.gz`, `vitalPeriodic.csv.gz`, `vitalAperiodic.csv.gz`)

## 3. Running Preprocessing (No Model Training)
```powershell
python -m ml.src.data.run_pipeline --config ml/configs/data_pipeline.yaml
```
Outputs (all gitignored):
- `ml/data/interim/splits.json` (canonical patient-level 70/15/15 split IDs)
- `ml/data/interim/data_quality_report.json` (counts, missingness, class balance)
- `ml/data/processed/{train,val,test}_vitals.parquet` (or `.csv` fallback)
- `ml/data/processed/feature_schema.json` (ordered feature list + SHA-256 hash)
