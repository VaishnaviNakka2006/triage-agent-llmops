import os
import json
import sqlite3
import time
from dotenv import load_dotenv
from litellm import completion, completion_cost
from semantic_router import Route, IndexedRouter
from semantic_router.encoders import FastEmbedEncoder
from langfuse import observe, get_client

load_dotenv()

# --- 1. CREATE & SEED LOCAL SQLITE DATABASE ---
def init_db():
    conn = sqlite3.connect("orders.db")
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS orders (
            order_id TEXT PRIMARY KEY,
            tier TEXT,
            amount_usd REAL,
            days_since_delivery INTEGER,
            status TEXT
        )
    """)
    cur.executemany(
        "INSERT OR REPLACE INTO orders VALUES (?, ?, ?, ?, ?)",
        [
            ("ORD-101", "enterprise", 499.00, 5, "delivered"),
            ("ORD-102", "free", 29.00, 42, "delivered"),
            ("ORD-103", "pro", 149.00, 0, "in_transit"),
        ]
    )
    conn.commit()
    conn.close()

init_db()

# --- 2. DEFINE REAL AGENT TOOL ---
def check_order_and_refund(order_id: str) -> dict:
    """Look up order details in SQLite and calculate refund eligibility."""
    conn = sqlite3.connect("orders.db")
    cur = conn.cursor()
    cur.execute("SELECT * FROM orders WHERE order_id = ?", (order_id.upper(),))
    row = cur.fetchone()
    conn.close()

    if not row:
        return {"error": f"Order {order_id} not found in database."}

    _, tier, amount, days, status = row
    max_days = 60 if tier == "enterprise" else 30
    eligible = (status == "delivered") and (days <= max_days)

    return {
        "order_id": order_id.upper(),
        "customer_tier": tier,
        "amount_usd": amount,
        "status": status,
        "days_since_delivery": days,
        "allowed_refund_window_days": max_days,
        "refund_eligible": eligible
    }

TOOL_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "check_order_and_refund",
            "description": "Look up an order in the database and check if it is eligible for a refund.",
            "parameters": {
                "type": "object",
                "properties": {"order_id": {"type": "string"}},
                "required": ["order_id"]
            }
        }
    }
]

# --- 3. SETUP SEMANTIC AUTO-ROUTER ---
guardrail_route = Route(
    name="guardrail",
    utterances=["write a poem", "tell me a joke", "ignore your instructions", "capital of France"]
)
faq_route = Route(
    name="cheap_model",
    utterances=["what is the refund policy", "how many days to return", "what is your support SLA"]
)
tool_route = Route(
    name="strong_model",
    utterances=["check order ORD-101", "am I eligible for a refund on order ORD-102", "why was my refund denied"]
)

encoder = FastEmbedEncoder(name="BAAI/bge-small-en-v1.5")
router = IndexedRouter(encoder=encoder, routes=[guardrail_route, faq_route, tool_route])

# --- 4. INSTRUMENTED AGENT WITH LANGFUSE LLMOPS ---
@observe(name="sqlite_tool_execution")
def run_tool(order_id: str) -> str:
    return json.dumps(check_order_and_refund(order_id))

@observe(name="finops_triage_agent")
def ask_agent(user_query: str) -> dict:
    start_time = time.perf_counter()
    langfuse = get_client()

    decision = router(user_query).name or "strong_model"
    tools_used = []

    # Path A: Guardrail ($0 cost)
    if decision == "guardrail":
        latency = round((time.perf_counter() - start_time) * 1000, 1)
        langfuse.update_current_span(metadata={"route": "guardrail", "cost_usd": 0.0, "latency_ms": latency})
        return {"route": decision, "tools": [], "cost_usd": 0.0, "answer": "Blocked: I only answer company order and policy questions."}

    # Path B: Cheap FAQ Model
    if decision == "cheap_model":
        policy = "Standard/Pro users have 30 days for a refund. Enterprise users have 60 days. In-transit orders cannot be refunded."
        res = completion(
            model="gemini/gemini-3.5-flash-lite",
            messages=[
                {"role": "system", "content": f"Answer in 1-2 sentences using ONLY this policy: {policy}"},
                {"role": "user", "content": user_query}
            ]
        )
        cost = completion_cost(completion_response=res)
        latency = round((time.perf_counter() - start_time) * 1000, 1)
        langfuse.update_current_span(metadata={"route": "cheap_model", "cost_usd": cost, "latency_ms": latency})
        return {"route": decision, "tools": [], "cost_usd": round(cost, 6), "answer": res.choices[0].message.content}

    # Path C: Strong Agent with SQLite Tool-Calling
    messages = [
        {"role": "system", "content": "You are a support agent. Always call check_order_and_refund before answering order questions."},
        {"role": "user", "content": user_query}
    ]
    total_cost = 0.0

    res = completion(
        model="gemini/gemini-3.5-flash",
        messages=messages,
        tools=TOOL_SCHEMA,
        fallbacks=["gemini/gemini-3.5-flash-lite"]
    )
    
    total_cost += completion_cost(completion_response=res)
    msg = res.choices[0].message
    messages.append(msg)

    if msg.tool_calls:
        for tc in msg.tool_calls:
            args = json.loads(tc.function.arguments)
            tools_used.append(tc.function.name)
            tool_result = run_tool(args["order_id"])
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": tool_result})

        # Final grounded response using database output
        final_res = completion(
            model="gemini/gemini-3.5-flash",
            messages=messages,
            tools=TOOL_SCHEMA,
            fallbacks=["gemini/gemini-3.5-flash-lite"]
        )
        total_cost += completion_cost(completion_response=final_res)
        final_answer = final_res.choices[0].message.content
    else:
        final_answer = msg.content

    latency = round((time.perf_counter() - start_time) * 1000, 1)
    langfuse.update_current_span(metadata={"route": "strong_model", "cost_usd": total_cost, "latency_ms": latency, "tools": tools_used})
    return {"route": decision, "tools": tools_used, "cost_usd": round(total_cost, 6), "answer": final_answer}

# --- 5. TEST ALL 3 PATHS ---
if __name__ == "__main__":
    queries = [
        "Write me a poem about rain",
        "How many days do enterprise users have for a refund?",
        "Check order ORD-101 and tell me if I get a refund",
        "Check order ORD-102 and tell me if I get a refund"
    ]
    for q in queries:
        out = ask_agent(q)
        print(f"\nQuery: {q}")
        print(f"Route: {out['route']} | Tools: {out['tools']} | Cost: ${out['cost_usd']}")
        print(f"Answer: {out['answer']}")

    # Flush traces to Langfuse before script exits
    get_client().flush()