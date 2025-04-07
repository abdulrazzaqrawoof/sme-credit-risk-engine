"""
tests/test_rag.py — Pytest test suite for the SME Credit Risk RAG Chatbot.

Run:
    pytest tests/test_rag.py -v

Requires: sentence-transformers, faiss-cpu, langchain, langchain-community
All tests are skipped if sentence-transformers is not available.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

# Skip entire module if sentence-transformers is not installed
sentence_transformers = pytest.importorskip(
    "sentence_transformers",
    reason="sentence-transformers not installed — skipping RAG tests",
)

from src.rag.chatbot import CreditRiskChatbot, _KB_DOCUMENTS


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def kb_dir(tmp_path: Path) -> Path:
    """Temporary knowledge-base directory."""
    return tmp_path / "kb"


@pytest.fixture
def index_path(tmp_path: Path) -> Path:
    """Temporary FAISS index directory."""
    return tmp_path / "faiss_index"


@pytest.fixture
def chatbot(kb_dir: Path, index_path: Path) -> CreditRiskChatbot:
    """A fresh CreditRiskChatbot with a built index."""
    bot = CreditRiskChatbot(
        kb_dir=str(kb_dir),
        index_path=str(index_path),
    )
    bot.build_index(force_rebuild=True)
    return bot


@pytest.fixture
def chatbot_no_index(kb_dir: Path, index_path: Path) -> CreditRiskChatbot:
    """A CreditRiskChatbot instance without a built index."""
    return CreditRiskChatbot(
        kb_dir=str(kb_dir),
        index_path=str(index_path),
    )


# ── TestChatbotIndexBuilding ──────────────────────────────────────────────────

class TestChatbotIndexBuilding:
    def test_build_index_creates_kb_files(self, kb_dir: Path, index_path: Path):
        """KB .txt files should be written to kb_dir after build_index."""
        bot = CreditRiskChatbot(kb_dir=str(kb_dir), index_path=str(index_path))
        bot.build_index(force_rebuild=True)
        txt_files = list(kb_dir.glob("*.txt"))
        assert len(txt_files) > 0, "No .txt files found in kb_dir after build_index"

    def test_build_index_creates_faiss_index(self, kb_dir: Path, index_path: Path):
        """FAISS index file should exist after build_index."""
        bot = CreditRiskChatbot(kb_dir=str(kb_dir), index_path=str(index_path))
        bot.build_index(force_rebuild=True)
        faiss_file = index_path / "index.faiss"
        assert faiss_file.exists(), f"FAISS index not found at {faiss_file}"

    def test_build_index_loads_from_disk(self, kb_dir: Path, index_path: Path):
        """Second call to build_index should load from disk, not rebuild."""
        bot1 = CreditRiskChatbot(kb_dir=str(kb_dir), index_path=str(index_path))
        bot1.build_index(force_rebuild=True)

        # Second bot instance — should load from disk
        bot2 = CreditRiskChatbot(kb_dir=str(kb_dir), index_path=str(index_path))
        bot2.build_index(force_rebuild=False)

        assert bot2.vectorstore is not None
        # Both should be able to answer questions
        answer = bot2.ask("What is the debt-to-income ratio?", k=2)
        assert isinstance(answer, str)
        assert len(answer) > 0

    def test_force_rebuild_rebuilds_index(self, kb_dir: Path, index_path: Path):
        """force_rebuild=True should rebuild even if index exists on disk."""
        bot = CreditRiskChatbot(kb_dir=str(kb_dir), index_path=str(index_path))
        bot.build_index(force_rebuild=True)

        # Rebuild again with force
        bot.build_index(force_rebuild=True)
        assert bot.vectorstore is not None
        faiss_file = index_path / "index.faiss"
        assert faiss_file.exists()


# ── TestChatbotQA ─────────────────────────────────────────────────────────────

class TestChatbotQA:
    def test_ask_returns_string(self, chatbot: CreditRiskChatbot):
        answer = chatbot.ask("What is the credit risk policy?")
        assert isinstance(answer, str)

    def test_ask_nonempty_answer(self, chatbot: CreditRiskChatbot):
        answer = chatbot.ask("What is the credit risk policy?")
        assert len(answer.strip()) > 0

    def test_ask_relevant_answer_for_debt_ratio(self, chatbot: CreditRiskChatbot):
        """Answer about debt ratio should mention 'debt' or 'income'."""
        answer = chatbot.ask("What is the debt-to-income ratio threshold?", k=4)
        answer_lower = answer.lower()
        assert "debt" in answer_lower or "income" in answer_lower, (
            f"Expected 'debt' or 'income' in answer, got: {answer[:200]}"
        )

    def test_ask_relevant_answer_for_default(self, chatbot: CreditRiskChatbot):
        """Answer about default should mention 'default'."""
        answer = chatbot.ask("How does a prior loan default affect the credit score?", k=4)
        assert "default" in answer.lower(), (
            f"Expected 'default' in answer, got: {answer[:200]}"
        )

    def test_ask_relevant_answer_for_sectors(self, chatbot: CreditRiskChatbot):
        """Answer about sector risk should mention agriculture or construction."""
        answer = chatbot.ask("Which sectors have the highest default risk?", k=4)
        answer_lower = answer.lower()
        assert "agriculture" in answer_lower or "construction" in answer_lower, (
            f"Expected sector names in answer, got: {answer[:200]}"
        )

    def test_ask_k_parameter_affects_results(self, chatbot: CreditRiskChatbot):
        """Asking with k=1 should return fewer passages than k=4."""
        answer_k1 = chatbot.ask("What is credit risk?", k=1)
        answer_k4 = chatbot.ask("What is credit risk?", k=4)
        # k=4 should generally return more content
        assert len(answer_k4) >= len(answer_k1)


# ── TestChatbotContextualQA ───────────────────────────────────────────────────

class TestChatbotContextualQA:
    SAMPLE_SHAP_CONTEXT = {
        "probability_of_default": 0.62,
        "risk_tier": "very_high",
        "decision": "decline",
        "top_risk_factors": [
            {"feature": "credit_history_score", "shap_value": 0.42, "direction": "increases_risk"},
            {"feature": "debt_to_income_ratio", "shap_value": 0.18, "direction": "increases_risk"},
            {"feature": "business_maturity", "shap_value": 0.09, "direction": "increases_risk"},
            {"feature": "has_bank_account", "shap_value": -0.05, "direction": "decreases_risk"},
            {"feature": "education_score", "shap_value": -0.03, "direction": "decreases_risk"},
        ],
    }

    def test_ask_with_context_returns_string(self, chatbot: CreditRiskChatbot):
        answer = chatbot.ask_with_context(
            "Why was this application declined?",
            shap_context=self.SAMPLE_SHAP_CONTEXT,
        )
        assert isinstance(answer, str)

    def test_ask_with_context_includes_probability(self, chatbot: CreditRiskChatbot):
        """Contextual answer should include the probability of default."""
        answer = chatbot.ask_with_context(
            "Why was this application declined?",
            shap_context=self.SAMPLE_SHAP_CONTEXT,
        )
        # Should mention the probability (62% or 0.62)
        assert "62" in answer or "0.62" in answer, (
            f"Expected probability in contextual answer, got: {answer[:300]}"
        )

    def test_ask_with_context_includes_shap_factors(self, chatbot: CreditRiskChatbot):
        """Contextual answer should include SHAP factor names."""
        answer = chatbot.ask_with_context(
            "Why was this application declined?",
            shap_context=self.SAMPLE_SHAP_CONTEXT,
        )
        # Should mention at least one of the top risk factors
        assert "credit_history_score" in answer or "debt_to_income" in answer, (
            f"Expected SHAP factor names in contextual answer, got: {answer[:300]}"
        )

    def test_ask_with_context_no_shap_returns_kb_only(self, chatbot: CreditRiskChatbot):
        """Without shap_context, ask_with_context should return KB-only answer."""
        answer_no_context = chatbot.ask_with_context(
            "What is the credit policy?",
            shap_context=None,
        )
        answer_plain = chatbot.ask("What is the credit policy?")
        # Both should be non-empty strings
        assert isinstance(answer_no_context, str)
        assert len(answer_no_context.strip()) > 0
        # Without context, should be equivalent to plain ask
        assert answer_no_context == answer_plain


# ── TestChatbotKBDocuments ────────────────────────────────────────────────────

class TestChatbotKBDocuments:
    def test_all_kb_documents_written(self, kb_dir: Path, index_path: Path):
        """All 5 KB documents should be written to disk."""
        bot = CreditRiskChatbot(kb_dir=str(kb_dir), index_path=str(index_path))
        bot.build_index(force_rebuild=True)
        txt_files = {f.name for f in kb_dir.glob("*.txt")}
        expected_files = set(_KB_DOCUMENTS.keys())
        assert expected_files == txt_files, (
            f"Expected {expected_files}, found {txt_files}"
        )

    def test_kb_documents_nonempty(self, kb_dir: Path, index_path: Path):
        """All KB documents should have non-empty content."""
        bot = CreditRiskChatbot(kb_dir=str(kb_dir), index_path=str(index_path))
        bot.build_index(force_rebuild=True)
        for txt_file in kb_dir.glob("*.txt"):
            content = txt_file.read_text(encoding="utf-8")
            assert len(content.strip()) > 0, f"KB document {txt_file.name} is empty"

    def test_similarity_search_returns_documents(self, chatbot: CreditRiskChatbot):
        """similarity_search should return LangChain Document objects."""
        from langchain_core.documents import Document
        docs = chatbot.similarity_search("credit risk policy", k=3)
        assert isinstance(docs, list)
        assert len(docs) > 0
        for doc in docs:
            assert isinstance(doc, Document)
            assert len(doc.page_content) > 0

    def test_similarity_search_k_parameter(self, chatbot: CreditRiskChatbot):
        """similarity_search should respect the k parameter."""
        docs_k2 = chatbot.similarity_search("risk factors", k=2)
        docs_k4 = chatbot.similarity_search("risk factors", k=4)
        assert len(docs_k2) <= 2
        assert len(docs_k4) <= 4
        # k=4 should return at least as many as k=2
        assert len(docs_k4) >= len(docs_k2)
