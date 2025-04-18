# SME Credit Risk Engine — Alternative Credit Scoring for Emerging Markets

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-green.svg)](https://fastapi.tiangolo.com/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0-orange.svg)](https://xgboost.readthedocs.io/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35-red.svg)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## Problem Statement

Over **1.7 billion adults** remain unbanked globally, and small-to-medium enterprises (SMEs) in emerging markets face a chronic credit gap estimated at **$5.2 trillion** annually. Traditional credit scoring models rely on formal financial histories — bank statements, credit bureau records, tax filings — that the majority of SMEs in Southeast Asia and Sub-Saharan Africa simply do not have. This leaves creditworthy businesses locked out of the formal lending system, stunting economic growth and perpetuating inequality.

The **SME Credit Risk Engine** addresses this gap by building an alternative credit scoring system that combines macroeconomic context (World Bank indicators), business profile signals, owner characteristics, and digital footprint data (online reviews, social media presence) to produce a probability-of-default score. The system is designed for deployment by microfinance institutions, digital lenders, and development finance organisations operating in the Philippines, Indonesia, Vietnam, Thailand, Kenya, and Nigeria — markets where the credit gap is most acute and where mobile-first digital infrastructure is rapidly expanding.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                        DATA SOURCES                                  │
│  ┌──────────────────┐   ┌──────────────────┐   ┌─────────────────┐  │
│  │  World Bank API  │   │  Synthetic SME   │   │  Future: Open   │  │
│  │  (wbgapi)        │   │  Loan Data       │   │  Banking APIs   │  │
│  └────────┬─────────┘   └────────┬─────────┘   └────────┬────────┘  │
└───────────┼──────────────────────┼─────────────────────┼────────────┘
            │                      │                      │
            ▼                      ▼                      ▼
┌─────────────────────────────────────────────────────────────────────┐
│                      INGESTION LAYER                                 │
│         src/ingestion/world_bank.py  |  src/ingestion/synthetic_data.py │
└──────────────────────────┬──────────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    FEATURE ENGINEERING                               │
│                   src/features/engineer.py                           │
│   Financial Ratios | Sector Risk | Credit History | Macro Overlays  │
└──────────────────────────┬──────────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────────────┐
│                      MODEL LAYER                                     │
│                    src/models/train.py                               │
│         XGBoost Classifier + SHAP Explainability + SMOTE            │
└──────────────────────────┬──────────────────────────────────────────┘
                           │
              ┌────────────┴────────────┐
              ▼                         ▼
┌─────────────────────┐   ┌─────────────────────────────────────────┐
│   REST API          │   │   RAG Chatbot                           │
│   src/api/main.py   │   │   src/rag/chatbot.py                    │
│   FastAPI + Pydantic│   │   LangChain + FAISS + HuggingFace       │
└──────────┬──────────┘   └─────────────────────────────────────────┘
           │
           ▼
┌─────────────────────────────────────────────────────────────────────┐
│                      DASHBOARD                                       │
│                     dashboard/app.py                                 │
│              Streamlit + Plotly (EDA | Predict | Metrics)           │
└─────────────────────────────────────────────────────────────────────┘
```

---

## Project Phases

| Phase | Description | Status |
|-------|-------------|--------|
| **Phase 1** | Data ingestion, synthetic data generation, feature engineering | Complete |
| **Phase 2** | XGBoost + LightGBM training, SMOTE, SHAP, full evaluation metrics | Complete |
| **Phase 3** | FastAPI REST API — `/predict`, `/predict/batch`, `/explain`, `/metrics` | Complete |
| **Phase 4** | RAG chatbot — LangChain + FAISS + 5 KB docs + contextual SHAP Q&A | Complete |
| **Phase 5** | Streamlit dashboard — EDA, Predict, Model Performance, RAG Chatbot tabs | Complete |
| **Phase 6** | Docker Compose, pytest suite (110 tests), production wiring | Complete |

---

## Tech Stack

| Category | Technology | Purpose |
|----------|-----------|---------|
| **Language** | Python 3.11 | Core runtime |
| **ML** | XGBoost, LightGBM, scikit-learn | Credit risk modelling |
| **Explainability** | SHAP | Feature attribution & adverse action notices |
| **Imbalanced data** | imbalanced-learn (SMOTE) | Handle ~20% default rate |
| **Data ingestion** | wbgapi, Faker | World Bank API + synthetic data |
| **Feature store** | pandas, numpy | Feature engineering pipeline |
| **API** | FastAPI, Pydantic, uvicorn | REST scoring endpoint |
| **RAG** | LangChain, FAISS, sentence-transformers | Credit analyst chatbot |
| **Dashboard** | Streamlit, Plotly | Interactive UI |
| **Database** | PostgreSQL 15, SQLAlchemy, Alembic | Application data store |
| **Config** | pydantic-settings, python-dotenv | Environment management |
| **Logging** | loguru | Structured logging |
| **Testing** | pytest | Unit & integration tests |
| **Containers** | Docker, docker-compose | Local dev environment |

---

## Setup Instructions

### Prerequisites
- Python 3.11+
- Docker & Docker Compose (for PostgreSQL)
- Git

### 1. Clone the repository

```bash
git clone https://github.com/your-org/sme-credit-risk.git
cd sme-credit-risk
```

### 2. Create a virtual environment

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

```bash
cp .env.example .env
# Edit .env if you need to change database credentials or paths
```

### 5. Start the database

```bash
docker-compose up -d
# PostgreSQL will be available at localhost:5432
# pgAdmin UI at http://localhost:5050 (admin@sme-credit.dev / admin)
```

### 6. Generate synthetic data

```bash
python -m src.ingestion.synthetic_data
# Saves 5 000 records to data/raw/sme_loan_applications.csv
```

### 7. (Optional) Fetch World Bank macro data

```bash
python -m src.ingestion.world_bank
# Saves macro indicators to data/external/world_bank_macro.csv
```

### 8. Run feature engineering

```bash
python -m src.features.engineer
# Saves feature matrix to data/processed/sme_features.csv
```

### 9. Train the model

```bash
python -m src.models.train
# Saves model artefacts to models/
```

### 10. Start the API

```bash
uvicorn src.api.main:app --reload --port 8000
# Docs at http://localhost:8000/docs
```

### 11. Launch the dashboard

```bash
streamlit run dashboard/app.py
# Opens at http://localhost:8501
```

### 12. Run tests

```bash
pytest tests/ -v
```

---

## Project Structure

```
sme-credit-risk/
├── .env.example              # Environment variable template
├── .gitignore
├── README.md
├── requirements.txt
├── docker-compose.yml        # PostgreSQL + pgAdmin
├── config/
│   └── settings.py           # Pydantic BaseSettings
├── data/
│   ├── raw/                  # Raw generated data (gitignored)
│   ├── processed/            # Feature matrices (gitignored)
│   └── external/             # World Bank data + FAISS index
├── src/
│   ├── ingestion/
│   │   ├── world_bank.py     # World Bank API ingester
│   │   └── synthetic_data.py # Synthetic SME data generator
│   ├── features/
│   │   └── engineer.py       # Feature engineering pipeline
│   ├── models/
│   │   └── train.py          # XGBoost training + SHAP
│   ├── rag/
│   │   └── chatbot.py        # LangChain RAG chatbot
│   └── api/
│       └── main.py           # FastAPI application
├── notebooks/
│   └── 01_eda.ipynb          # Exploratory data analysis
├── dashboard/
│   └── app.py                # Streamlit dashboard
└── tests/
    └── test_ingestion.py     # pytest unit tests
```

---

## API Reference

Once the server is running, visit `http://localhost:8000/docs` for the interactive Swagger UI.

### POST `/predict`

Score a single loan application.

```json
{
  "country_code": "PH",
  "sector": "retail",
  "years_in_operation": 5,
  "num_employees": 8,
  "monthly_revenue_usd": 12000,
  "monthly_expenses_usd": 8000,
  "has_existing_loan": false,
  "num_previous_loans": 1,
  "previous_loan_default": false,
  "has_bank_account": true,
  "has_business_registration": true,
  "google_review_score": 4.2,
  "social_media_presence": true,
  "owner_age": 38,
  "owner_education": "bachelor",
  "loan_amount_requested_usd": 25000,
  "loan_term_months": 24,
  "application_year": 2024,
  "application_month": 6
}
```

**Response:**
```json
{
  "probability_of_default": 0.0823,
  "risk_tier": "low",
  "decision": "approve",
  "top_risk_factors": [
    {"feature": "debt_to_income_ratio", "shap_value": 0.0412, "direction": "increases_risk"},
    {"feature": "credit_history_score", "shap_value": -0.0318, "direction": "decreases_risk"}
  ],
  "model_version": "0.1.0"
}
```

---

## Skills Demonstrated

This project is designed to showcase a comprehensive ML engineering skill set relevant to data science and ML engineering roles:

| Skill Area | Implementation |
|-----------|---------------|
| **End-to-end ML pipeline** | Data ingestion → feature engineering → model training → API serving |
| **Alternative data** | World Bank macroeconomic overlays, digital footprint features |
| **Imbalanced classification** | SMOTE oversampling, `scale_pos_weight`, stratified splits |
| **Explainable AI (XAI)** | SHAP TreeExplainer, feature importance, adverse action notices |
| **Production API design** | FastAPI, Pydantic v2 validation, batch endpoints, health checks |
| **RAG / LLM integration** | LangChain, FAISS vector store, sentence-transformers embeddings |
| **Data visualisation** | Streamlit dashboard, Plotly interactive charts |
| **Software engineering** | Type hints, docstrings, loguru logging, pytest, modular architecture |
| **DevOps** | Docker Compose, environment management, `.env` configuration |
| **Domain knowledge** | Emerging market credit risk, SME lending, regulatory considerations |

---

## Contributing

Pull requests are welcome. For major changes, please open an issue first to discuss what you would like to change.

## License

[MIT](LICENSE)
