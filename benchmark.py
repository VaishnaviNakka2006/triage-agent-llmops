from litellm import completion, completion_cost
from app import ask_agent

QUERIES = [
    "Write me a poem about rain",
    "How many days do enterprise users have for a refund?",
    "Check order ORD-101 and tell me if I get a refund",
    "Check order ORD-102 and tell me if I get a refund",
]

routed_cost = sum(ask_agent(q)["cost_usd"] for q in QUERIES)

naive_cost = 0.0
for q in QUERIES:
    res = completion(model="gemini/gemini-3.5-flash", messages=[{"role": "user", "content": q}])
    naive_cost += completion_cost(completion_response=res)

savings = ((naive_cost - routed_cost) / naive_cost) * 100

print("\n| Architecture | 4-Query Batch Cost | Savings vs. Baseline |")
print("| :--- | :--- | :--- |")
print(f"| Always-Strong Model (Naive) | ${naive_cost:.6f} | 0.0% |")
print(f"| Semantic Auto-Router (Ours) | ${routed_cost:.6f} | **{savings:.1f}% saved** |")