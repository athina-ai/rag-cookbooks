"""Integration tests for MiniMax LLM provider.

These tests make real API calls to verify end-to-end functionality.
Set MINIMAX_API_KEY in the environment to run them.

Run with:
    MINIMAX_API_KEY=your-key pytest tests/test_integration.py -v
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from utils.llm_provider import get_llm, get_embeddings

MINIMAX_API_KEY = os.environ.get("MINIMAX_API_KEY", "")
skip_no_key = pytest.mark.skipif(
    not MINIMAX_API_KEY, reason="MINIMAX_API_KEY not set"
)


@skip_no_key
class TestMiniMaxLLMIntegration:
    def test_basic_completion(self):
        llm = get_llm(provider="minimax", temperature=0)
        response = llm.invoke("What is 2 + 2? Reply with just the number.")
        assert "4" in response.content

    def test_m2_5_highspeed(self):
        llm = get_llm(
            provider="minimax",
            model="MiniMax-M2.5-highspeed",
            temperature=0,
        )
        response = llm.invoke("Say hello in one word.")
        assert len(response.content) > 0

    def test_streaming(self):
        llm = get_llm(provider="minimax", temperature=0)
        chunks = list(llm.stream("Count from 1 to 3."))
        assert len(chunks) > 0
        full = "".join(c.content for c in chunks)
        assert "1" in full and "2" in full and "3" in full


@skip_no_key
class TestMiniMaxRAGIntegration:
    def test_rag_chain_with_minimax(self):
        """Test a minimal RAG chain with MiniMax as the LLM."""
        from langchain_core.prompts import ChatPromptTemplate
        from langchain_core.output_parsers import StrOutputParser
        from langchain_core.runnables import RunnablePassthrough

        llm = get_llm(provider="minimax", temperature=0)

        template = (
            "Answer the question based on the context.\n"
            "Context: World War I ended on November 11, 1918.\n"
            "Question: {input}\n"
            "Answer:"
        )
        prompt = ChatPromptTemplate.from_template(template)

        chain = (
            {"input": RunnablePassthrough()}
            | prompt
            | llm
            | StrOutputParser()
        )

        response = chain.invoke("When did WW1 end?")
        assert "1918" in response or "November" in response
