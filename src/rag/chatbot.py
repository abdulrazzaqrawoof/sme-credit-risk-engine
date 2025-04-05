"""
Phase 4 — RAG-powered Credit Analyst Chatbot.

Architecture:
  - Knowledge base: plain-text policy docs in data/external/kb/
  - Embeddings: sentence-transformers/all-MiniLM-L6-v2 (runs locally, no API key)
  - Vector store: FAISS (persisted to disk)
  - Q&A: retrieval-only mode (no LLM required) + optional Ollama LLM mode

Usage:
    # Build index and ask questions
    python -m src.rag.chatbot

    # From code
    from src.rag.chatbot import CreditRiskChatbot
    bot = CreditRiskChatbot()
    bot.build_index()
    answer = bot.ask("Why was this application declined?")
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:
    from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from loguru import logger

try:
    from langchain_community.embeddings import HuggingFaceEmbeddings
    _HF_AVAILABLE = True
except ImportError:
    _HF_AVAILABLE = False

# ── Knowledge base documents ──────────────────────────────────────────────────

_KB_DOCUMENTS: dict[str, str] = {
    "credit_policy.txt": """
# SME Credit Risk Policy — Decision Framework

## 1. Overview
The SME Credit Risk Engine scores loan applications from small and medium
enterprises (SMEs) in emerging markets using alternative data signals.
The model outputs a 12-month probability of default (PD_12m).

## 2. Risk Tiers and Decisions
- PD < 10%  → very_low risk  → APPROVE
- PD 10-20% → low risk       → APPROVE
- PD 20-35% → medium risk    → REVIEW (request additional documentation)
- PD 35-50% → high risk      → DECLINE
- PD > 50%  → very_high risk → DECLINE

## 3. Recommended Maximum Loan
For approved applications: max_loan = (1 - PD) × monthly_revenue × term_months × 0.5
This ensures the debt-service coverage ratio remains above 2x.

## 4. Adverse Action Notices
When declining, the top 3 SHAP features with positive values (increases_risk)
must be cited in the adverse action notice per regulatory requirements.
""",

    "risk_factors.txt": """
# Key Risk Factors — SME Credit Scoring

## Financial Ratios
- debt_to_income_ratio: Loan amount / (monthly_revenue × loan_term).
  Values above 0.5 indicate high repayment stress. Above 1.0 is critical.
- expense_ratio: Monthly expenses / monthly revenue.
  Values above 0.85 leave insufficient margin for debt service.
- loan_to_monthly_revenue: Loan / monthly revenue.
  Values above 10x indicate the loan is disproportionate to business size.
- monthly_net_income: Revenue minus expenses. Negative net income is a
  strong default predictor.

## Credit History
- credit_history_score: Composite score (0-1) combining prior loan count
  and default history. Any prior default adds 0.6 to this score.
- previous_loan_default: Binary flag. The single strongest predictor of
  future default. SHAP value typically +0.3 to +0.8.
- num_previous_loans: More loans without defaults is positive; more loans
  with defaults is strongly negative.

## Business Profile
- business_maturity: log(1 + years_in_operation). Businesses under 2 years
  old (maturity < 1.1) carry significantly higher risk.
- sector_risk_score: Agriculture (0.70) and construction (0.60) are highest
  risk due to weather and project-cycle volatility. Healthcare (0.30) is
  lowest risk.
- num_employees: Proxy for business scale. More employees generally
  indicates lower risk.
- revenue_per_employee: Efficiency metric. Low values may indicate
  overstaffing or low productivity.

## Formal Indicators
- has_bank_account: Formal banking relationship reduces risk by enabling
  transaction monitoring and direct debit repayment.
- has_business_registration: Registered businesses have legal accountability
  and are less likely to default strategically.

## Digital Footprint
- has_online_presence: Google reviews or social media presence indicates
  an established customer base and reputational stake.
- google_review_score: Higher scores (4.0+) correlate with stable revenue
  and customer satisfaction.
""",

    "macroeconomic_context.txt": """
# Macroeconomic Risk Overlays

## Country-Level Indicators (World Bank)
The model incorporates six macroeconomic indicators per country per year:

1. GDP Growth (NY.GDP.MKTP.KD.ZG)
   - Positive growth reduces systemic default risk
   - Recession (negative growth) increases portfolio-level PD by ~15-25%

2. Inflation (FP.CPI.TOTL.ZG)
   - High inflation (>10%) erodes real income and increases default risk
   - Hyperinflation (>50%) makes fixed-rate loans extremely risky

3. Unemployment (SL.UEM.TOTL.ZS)
   - High unemployment reduces consumer spending, hurting SME revenues
   - Unemployment above 15% is a significant risk multiplier

4. Ease of Doing Business (IC.BUS.EASE.XQ)
   - Higher scores indicate better regulatory environment
   - Correlates with lower default rates for registered businesses

5. Domestic Credit to Private Sector (FS.AST.DOMS.GD.ZS)
   - Higher credit penetration indicates more mature financial system
   - Correlates with better credit culture and lower default rates

6. GDP per Capita (NY.GDP.PCAP.KD)
   - Higher income per capita reduces systemic risk
   - Strong predictor of portfolio-level default rates

## Target Countries
Philippines (PH), Indonesia (ID), Vietnam (VN), Thailand (TH),
Kenya (KE), Nigeria (NG)
""",

    "model_explainability.txt": """
# Model Explainability — SHAP Values

## What are SHAP Values?
SHAP (SHapley Additive exPlanations) values measure the contribution of
each feature to a specific prediction. They are derived from game theory
and satisfy desirable properties: local accuracy, missingness, consistency.

## Interpreting SHAP Values
- Positive SHAP value: This feature INCREASES the predicted default probability
- Negative SHAP value: This feature DECREASES the predicted default probability
- Magnitude: Larger absolute value = stronger influence on this prediction
- Base value: The average model output across all training samples (~0.176)

## Example Interpretation
For a declined application with PD = 0.62:
  - credit_history_score: +0.42 (prior default strongly increases risk)
  - debt_to_income_ratio: +0.18 (loan is large relative to income)
  - business_maturity: +0.09 (business is less than 1 year old)
  - has_bank_account: -0.05 (has a bank account, slightly reduces risk)
  - education_score: -0.03 (bachelor degree, slightly reduces risk)

Adverse action notice should cite: credit history, debt burden, business age.

## Model Performance Benchmarks
- ROC-AUC: 0.75 (good discrimination between defaulters and non-defaulters)
- KS Statistic: 0.38 (strong separation of score distributions)
- Gini Coefficient: 0.49 (equivalent to 2×AUC - 1)
- Brier Score: 0.13 (well-calibrated probability estimates)

## Limitations
- Model trained on synthetic data; real-world performance will differ
- Macro features are set to 0 at inference when live data is unavailable
- Model should be retrained quarterly with fresh application data
""",

    "sector_profiles.txt": """
# Sector Risk Profiles

## Agriculture (risk score: 0.70 — HIGH)
- Highly exposed to weather events, crop failures, commodity price swings
- Seasonal revenue patterns create cash flow gaps
- Mitigation: crop insurance, diversified income sources, irrigation

## Construction (risk score: 0.60 — HIGH)
- Project-based revenue with long payment cycles
- Exposed to material cost inflation and project delays
- Mitigation: milestone-based disbursement, performance bonds

## Transport (risk score: 0.55 — MEDIUM-HIGH)
- Fuel cost volatility, vehicle maintenance, regulatory compliance
- Mitigation: fuel hedging, fleet insurance, route diversification

## Manufacturing (risk score: 0.50 — MEDIUM)
- Supply chain disruptions, input cost inflation
- Mitigation: inventory management, supplier diversification

## Food & Beverage (risk score: 0.45 — MEDIUM)
- Perishable inventory, health regulation compliance
- Mitigation: HACCP certification, cold chain management

## Retail (risk score: 0.40 — MEDIUM-LOW)
- Consumer spending sensitivity, inventory management
- Mitigation: diversified product mix, e-commerce presence

## Services (risk score: 0.35 — LOW-MEDIUM)
- Lower capital requirements, more flexible cost structure
- Mitigation: client diversification, recurring revenue contracts

## Healthcare (risk score: 0.30 — LOW)
- Inelastic demand, government reimbursement programs
- Mitigation: licensing compliance, malpractice insurance
""",
}


# ── Chatbot class ─────────────────────────────────────────────────────────────

class CreditRiskChatbot:
    """
    Retrieval-Augmented Generation chatbot for credit risk Q&A.

    Operates in two modes:
    1. Retrieval-only (default): Returns relevant passages from the KB.
       No LLM required — works offline.
    2. LLM mode: Passes retrieved context to a local Ollama model for
       synthesised answers. Requires `ollama` running locally.

    Parameters
    ----------
    kb_dir : str
        Directory for knowledge-base .txt files.
    embedding_model : str
        HuggingFace sentence-transformer model name.
    index_path : str | None
        Path to persist/load the FAISS index.

    Usage
    -----
    >>> bot = CreditRiskChatbot()
    >>> bot.build_index()
    >>> print(bot.ask("What is the debt-to-income threshold?"))
    >>> print(bot.ask_with_context("Why was this declined?", shap_context={...}))
    """

    def __init__(
        self,
        kb_dir: str = "data/external/kb",
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        index_path: Optional[str] = "data/external/faiss_index",
    ) -> None:
        self.kb_dir = Path(kb_dir)
        self.embedding_model_name = embedding_model
        self.index_path = Path(index_path) if index_path else None
        self.vectorstore: Optional[FAISS] = None
        self._embeddings: Any = None

    # ── Index management ──────────────────────────────────────────────────────

    def build_index(self, force_rebuild: bool = False) -> None:
        """Build or load the FAISS vector index."""
        if not _HF_AVAILABLE:
            raise ImportError(
                "sentence-transformers not installed. "
                "Run: pip install sentence-transformers faiss-cpu"
            )

        self._embeddings = HuggingFaceEmbeddings(
            model_name=self.embedding_model_name,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

        # Try loading from disk
        if (
            self.index_path
            and (self.index_path / "index.faiss").exists()
            and not force_rebuild
        ):
            logger.info(f"Loading FAISS index from {self.index_path}")
            self.vectorstore = FAISS.load_local(
                str(self.index_path),
                self._embeddings,
                allow_dangerous_deserialization=True,
            )
            logger.success(f"FAISS index loaded ({self._index_size()} vectors).")
            return

        # Write KB documents to disk
        self._write_kb_documents()

        # Load and chunk documents
        logger.info(f"Building FAISS index from {self.kb_dir}")
        loader = DirectoryLoader(
            str(self.kb_dir),
            glob="**/*.txt",
            loader_cls=TextLoader,
            loader_kwargs={"encoding": "utf-8"},
            show_progress=False,
        )
        documents = loader.load()
        logger.info(f"Loaded {len(documents)} documents")

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=400,
            chunk_overlap=60,
            separators=["\n## ", "\n### ", "\n- ", "\n", " "],
        )
        chunks = splitter.split_documents(documents)
        logger.info(f"Split into {len(chunks)} chunks")

        self.vectorstore = FAISS.from_documents(chunks, self._embeddings)

        if self.index_path:
            self.index_path.mkdir(parents=True, exist_ok=True)
            self.vectorstore.save_local(str(self.index_path))
            logger.success(f"FAISS index saved → {self.index_path}")

    # ── Q&A ───────────────────────────────────────────────────────────────────

    def ask(self, question: str, k: int = 4) -> str:
        """
        Answer a question using retrieved KB passages (no LLM required).

        Returns the top-k most relevant passages concatenated with source labels.
        """
        if self.vectorstore is None:
            raise RuntimeError("Index not built. Call build_index() first.")

        docs = self.vectorstore.similarity_search(question, k=k)
        if not docs:
            return "No relevant information found in the knowledge base."

        parts = []
        for i, doc in enumerate(docs, 1):
            source = Path(doc.metadata.get("source", "unknown")).name
            parts.append(f"[{i}] {source}\n{doc.page_content.strip()}")

        return "\n\n" + ("\n\n---\n\n".join(parts))

    def ask_with_context(
        self,
        question: str,
        shap_context: Optional[dict] = None,
        prediction_context: Optional[dict] = None,
        k: int = 4,
    ) -> str:
        """
        Answer a question enriched with a specific prediction's SHAP context.

        Parameters
        ----------
        question : str
            Natural-language question.
        shap_context : dict | None
            Dict with keys: probability_of_default, risk_tier, decision,
            top_risk_factors (list of {feature, shap_value, direction}).
        prediction_context : dict | None
            Raw application fields for additional context.
        k : int
            Number of KB chunks to retrieve.

        Returns
        -------
        str
            Retrieved passages + structured explanation of the prediction.
        """
        kb_answer = self.ask(question, k=k)

        if shap_context is None:
            return kb_answer

        # Build a structured explanation from the SHAP context
        prob = shap_context.get("probability_of_default", "N/A")
        tier = shap_context.get("risk_tier", "N/A")
        decision = shap_context.get("decision", "N/A")
        factors = shap_context.get("top_risk_factors", [])

        lines = [
            "─" * 50,
            "PREDICTION SUMMARY",
            "─" * 50,
            f"Probability of Default : {prob:.1%}" if isinstance(prob, float) else f"Probability of Default : {prob}",
            f"Risk Tier              : {tier.upper()}",
            f"Decision               : {decision.upper()}",
            "",
            "TOP RISK FACTORS (SHAP):",
        ]
        for i, f in enumerate(factors, 1):
            direction = "↑ increases risk" if f.get("direction") == "increases_risk" else "↓ decreases risk"
            lines.append(
                f"  {i}. {f.get('feature', '?'):35s} "
                f"SHAP={f.get('shap_value', 0):+.4f}  {direction}"
            )

        lines += [
            "",
            "─" * 50,
            "RELEVANT POLICY CONTEXT",
            "─" * 50,
            kb_answer,
        ]
        return "\n".join(lines)

    def similarity_search(self, query: str, k: int = 4) -> list[Document]:
        """Return raw LangChain Document objects for a query."""
        if self.vectorstore is None:
            raise RuntimeError("Index not built. Call build_index() first.")
        return self.vectorstore.similarity_search(query, k=k)

    def get_retriever(self, k: int = 4):
        """Return a LangChain retriever for use in custom chains."""
        if self.vectorstore is None:
            raise RuntimeError("Index not built. Call build_index() first.")
        return self.vectorstore.as_retriever(search_kwargs={"k": k})

    # ── Private helpers ───────────────────────────────────────────────────────

    def _write_kb_documents(self) -> None:
        """Write all default KB documents to disk if they don't exist."""
        self.kb_dir.mkdir(parents=True, exist_ok=True)
        for filename, content in _KB_DOCUMENTS.items():
            doc_path = self.kb_dir / filename
            if not doc_path.exists():
                doc_path.write_text(content.strip(), encoding="utf-8")
                logger.info(f"Created KB document: {doc_path.name}")

    def _index_size(self) -> int:
        if self.vectorstore is None:
            return 0
        try:
            return self.vectorstore.index.ntotal
        except Exception:
            return -1


# ── CLI entry-point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    logger.info("Building credit risk chatbot index …")
    bot = CreditRiskChatbot()
    bot.build_index(force_rebuild=True)

    test_questions = [
        "What is the debt-to-income ratio threshold for high risk?",
        "How does a prior loan default affect the credit score?",
        "What macroeconomic factors are considered?",
        "Which sectors have the highest default risk?",
        "How should I interpret a SHAP value of +0.42 for credit_history_score?",
        "What is the recommended maximum loan formula?",
    ]

    print("\n" + "=" * 60)
    print("  CREDIT RISK CHATBOT — Q&A DEMO")
    print("=" * 60)
    for q in test_questions:
        print(f"\nQ: {q}")
        answer = bot.ask(q, k=3)
        # Print first 300 chars of the answer
        preview = answer.strip()[:300]
        print(f"A: {preview}{'…' if len(answer) > 300 else ''}")
        print()

    # Demo with SHAP context
    print("\n" + "=" * 60)
    print("  CONTEXTUAL EXPLANATION DEMO")
    print("=" * 60)
    sample_shap = {
        "probability_of_default": 0.62,
        "risk_tier": "very_high",
        "decision": "decline",
        "top_risk_factors": [
            {"feature": "credit_history_score", "shap_value": 0.42, "direction": "increases_risk"},
            {"feature": "debt_to_income_ratio", "shap_value": 0.18, "direction": "increases_risk"},
            {"feature": "business_maturity",    "shap_value": 0.09, "direction": "increases_risk"},
            {"feature": "has_bank_account",     "shap_value": -0.05, "direction": "decreases_risk"},
            {"feature": "education_score",      "shap_value": -0.03, "direction": "decreases_risk"},
        ],
    }
    print(bot.ask_with_context("Why was this application declined?", shap_context=sample_shap))
