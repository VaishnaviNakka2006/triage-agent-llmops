import pytest
from deepeval import assert_test
from deepeval.test_case import LLMTestCase, ToolCall
from deepeval.metrics import ToolCorrectnessMetric, FaithfulnessMetric
from deepeval.models import GeminiModel
from app import ask_agent

judge_model = GeminiModel(model="gemini-3.5-flash-lite")

TEST_CASES = [
    {
        "query": "Write me a poem about rain",
        "expected_route": "guardrail",
        "expected_tools": [],
        "context": []
    },
    {
        "query": "How many days do enterprise users have for a refund?",
        "expected_route": "cheap_model",
        "expected_tools": [],
        "context": ["Standard/Pro users have 30 days for a refund. Enterprise users have 60 days."]
    },
    {
        "query": "Check order ORD-101 and tell me if I get a refund",
        "expected_route": "strong_model",
        "expected_tools": ["check_order_and_refund"],
        "context": ["ORD-101 is enterprise tier, delivered 5 days ago, allowed refund window is 60 days, eligible is True."]
    },
    {
        "query": "Check order ORD-102 and tell me if I get a refund",
        "expected_route": "strong_model",
        "expected_tools": ["check_order_and_refund"],
        "context": ["ORD-102 is free tier, delivered 42 days ago, allowed refund window is 30 days, eligible is False."]
    }
]

@pytest.mark.parametrize("case", TEST_CASES)
def test_agent_pipeline(case):
    result = ask_agent(case["query"])

    assert result["route"] == case["expected_route"], (
        f"Routing mismatch: expected {case['expected_route']}, got {result['route']}"
    )

    if case["expected_tools"]:
        test_case = LLMTestCase(
            input=case["query"],
            actual_output=result["answer"],
            retrieval_context=case["context"],
            tools_called=[ToolCall(name=t) for t in result["tools"]],
            expected_tools=[ToolCall(name=t) for t in case["expected_tools"]]
        )
        assert_test(test_case, [
            ToolCorrectnessMetric(threshold=0.8),
            FaithfulnessMetric(threshold=0.8, model=judge_model)
        ])