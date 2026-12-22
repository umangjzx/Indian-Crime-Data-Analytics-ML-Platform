# 🚔 Indian Crime Data Analytics & Machine Learning Platform

A full-featured Streamlit dashboard for analyzing, visualizing, and predicting crime trends across Indian states and districts. Includes EDA, ML prediction, clustering, trend analysis, and exportable filters.

---

## 🌟 Features

### 📊 Data Overview
- Dataset summary & statistics  
- Missing value detection  
- Automatic TOTAL_IPC generation  
- Cleaned columns & structure preview  

### 🔍 Exploratory Data Analysis
- Crime distribution charts  
- State-wise & district-wise analysis  
- Correlation heatmap  
- Year-wise trends  

### 🤖 Machine Learning – Crime Prediction
- Random Forest & Gradient Boosting models  
- MAE, RMSE, R² Score evaluation  
- Prediction vs Actual graph  
- Feature importance charts  

### 🗺 State Clustering
- K-Means clustering  
- PCA-based 2D visualization  
- States grouped by crime pattern similarity  

### 📈 Crime Trends
- Year-wise trends for selected crime types  
- Top states ranking  
- Multi-crime year comparison  

### 🛠 Custom Analysis
- Compare multiple states  
- Compare crime categories  
- Apply filters (year/state)  
- Export filtered data  

---

## 🧠 Tech Stack

| Component | Technology |
|----------|------------|
| UI | Streamlit |
| Data Processing | Pandas, NumPy |
| Visualizations | Plotly, Seaborn, Matplotlib |
| Machine Learning | Scikit-learn (RF, GB, KMeans, PCA) |
| File Support | CSV Upload |

---

## Architecture

```mermaid
flowchart LR
    subgraph v1["v1 Streamlit dashboard"]
        UP["Uploaded CSV"]
        APP["app.py<br/>6 pages: EDA, prediction, clustering, trends"]
        UP --> APP
    end
    subgraph v2["v2 crimeintel analytics API"]
        CLIENT["Client"]
        API["FastAPI api.py<br/>GET /health and POST /analyze"]
        DATA["data.py<br/>clean and drop aggregate rows"]
        BRIEFB["brief.py<br/>build summary and Briefer"]
        ANA["analyze.py<br/>YoY anomalies and KMeans clusters"]
        FC["forecast.py<br/>rolling origin check and next year"]
        LLM["llm.py<br/>optional LLM"]
        CLIENT -->|"csv text"| API
        API --> DATA
        API --> BRIEFB
        BRIEFB --> ANA
        BRIEFB --> FC
        API --> ANA
        API --> FC
        BRIEFB -.->|"optional reword"| LLM
    end
    subgraph v3["v3 real NCRB data"]
        GOV["data.gov.in API"]
        NCRB["ncrb.py refresh"]
        SNAP["data/ncrb_state_ipc.csv"]
        REAL["real_eval.py"]
        OUT["results/real_state_forecast.json"]
        GOV --> NCRB --> SNAP
        SNAP --> REAL
        REAL --> FC
        REAL --> OUT
    end
```

- **v1 dashboard**: `app.py` (Streamlit, one file; upload a CSV and pick a page from the sidebar).
- **API**: `crimeintel/api.py` (FastAPI: `/health`, `POST /analyze`), served by the `Dockerfile`.
- **Cleaning and analysis**: `crimeintel/data.py`, `crimeintel/analyze.py` (anomalies, state clusters), `crimeintel/forecast.py` (rolling-origin check against baselines).
- **Brief**: `crimeintel/brief.py` and `crimeintel/llm.py` (rule text, optionally reworded by an OpenAI-compatible LLM when configured).
- **Real data**: `crimeintel/ncrb.py` (refresh from data.gov.in into `data/ncrb_state_ipc.csv`), `crimeintel/real_eval.py` (writes `results/real_state_forecast.json`).

## 📦 Installation

### 1️⃣ Clone the repository
```bash
git clone https://github.com/umangjzx/Indian-Crime-Data-Analytics-ML-Platform.git
cd Indian-Crime-Data-Analytics-ML-Platform

---

## v2: analytics API (`crimeintel/`)

```bash
pip install -r requirements-api.txt
python -m crimeintel.api        # http://127.0.0.1:8000/docs
# POST /analyze  {"csv": "<NCRB-style CSV text>", "clusters": 4}
```

Returns the latest-year top states, **year-on-year anomalies** (robust z-score over all districts, small bases skipped), a **rolling-origin forecast check** against naive baselines, next-year forecasts for the top districts, **state clusters by crime mix**, and a brief. An optional LLM (`LLM_PROVIDER`: Ollama, Groq, Gemini, OpenRouter; see `.env.example`) may reword the brief but must keep every number and add none, otherwise the computed text is returned.

### What the dashboard's "Crime Prediction" page actually does

It predicts `TOTAL_IPC` from the individual crime columns, but `TOTAL_IPC` **is** the sum of those columns (the app builds it that way). That is the target computed from its own inputs, so the reported R2 is close to 1 and means nothing. Demonstrated on a synthetic NCRB-shaped table (the real NCRB file was not available in this checkout, so this shows the mechanism, not the real data's number): same recipe gives R2 = 0.998. Related issues in `app.py`:

- The sum is taken over **every numeric column except YEAR**, so a file that already has aggregate columns is double-counted; rows named `TOTAL`/`ZZ TOTAL` are not removed, so states are double-counted too. `crimeintel.data.clean` drops aggregate rows, never sums aggregate columns, and collapses duplicate rows.
- Random train/test split of district-years lets the same district appear on both sides. The v2 forecast trains on years `< Y` and tests on year `Y` (rolling origin) and compares with "same as last year" and "3-year mean".
- State clustering used raw totals, so it mostly groups states by size. v2 clusters on each state's crime **mix** (shares).
- No population data, so everything is counts, not rates. The API says so in every response.

On the synthetic table the gradient-boosting model does **not** clearly beat the 3-year-mean baseline (12.6% vs 12.1% MAPE); expect that to be true on real data too unless there are real trends, which is why the baseline is always shown. Crime statistics reflect reporting practices as well as crime; do not use for decisions about individuals or communities.

### v3: real NCRB data, and what it showed

Everything above was checked on synthetic data because the real file was missing. `crimeintel/ncrb.py` now pulls NCRB's **state-wise IPC crime totals for 2014 to 2023** from data.gov.in (the 2023 "Crime in India" tables appeared in mid-2026) into `data/ncrb_state_ipc.csv`: 33 states and UTs, 10 years, committed so tests run offline. Refresh with `python -m crimeintel.ncrb refresh` (key in a gitignored `.env`). Jammu & Kashmir, Ladakh and Dadra & Nagar Haveli / Daman & Diu are left out because their boundaries changed in 2019-20. These are state totals, not district records, so the district-level features of the API are not exercised by this data.

Rolling-origin forecast check on the real series (`python -m crimeintel.real_eval`, `results/real_state_forecast.json`), mean absolute percentage error per state-year:

| | Gradient boosting | "Same as last year" | 3-year mean |
|---|---|---|---|
| All folds, 2018 to 2023 | 16.6% | **14.7%** | 16.8% |
| Years not touched by the 2020 spike (2018, 2019, 2023) | 11.3% | **10.5%** | 15.5% |

**The model does not beat "same as last year" on real data.** That is the result the synthetic check already hinted at, now confirmed. Use the baseline.

The data also contains a break no model would predict: **Tamil Nadu recorded 891,700 IPC crimes in 2020, 5.3 times its 2019 figure (168,116), then 322,852 in 2021 and 193,913 in 2022**. The median state was flat (0.98x). Gujarat (2.7x) and Puducherry (2.1x) also jumped. The crime-head tables (data.gov.in, 2019, 2020, 2021) locate it but do not explain it: **750,300 of Tamil Nadu's 891,700 cases in 2020 (84%) sit in the residual "Other IPC crimes" category** (158,695 of 322,852 in 2021), which these tables do not itemise. It is not violent or property crime: murder, hurt, theft and road-accident heads are in line with other years. Section 188 (disobeying a public servant's order, the usual lockdown-violation charge) is itemised but accounts for only 4,605 cases in 2020 and 11,331 in 2021, so it is not the explanation by itself. A pandemic-rule enforcement surge is plausible but unconfirmed; settling it needs NCRB's own notes or the state's records. Either way, raw IPC totals for 2020 to 2022 are not comparable with other years, and the anomaly detector will flag them correctly but for administrative reasons, not because crime changed.

The Streamlit app (`app.py`) is unchanged.

```bash
pip install -r requirements-dev.txt && python -m pytest     # 11 tests, synthetic data
```
