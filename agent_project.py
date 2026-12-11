
from __future__ import annotations

import ast
import json
import operator
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

# ---------------------------- Mock data and tools ----------------------------

MAX_ITERATIONS = 15
FINAL_ANSWER_MARKER = "Final Answer"
ERROR_STOP = "unrecoverable_error"
TOKEN_BUDGET = 2_000
STATE_FILE = Path(__file__).with_name("finished_state.json")

MOCK_SALES = {
    "January": 410_000,
    "February": 455_000,
    "March": 482_000,
    "April": 501_000,
    "November": 530_000,
}


def get_sales(month: str) -> int:
    """Return mock total sales for a month."""
    if not isinstance(month, str) or not month.strip():
        raise ValueError("month is required")
    if month not in MOCK_SALES:
        raise ValueError(f"no mock sales data for month: {month}")
    return MOCK_SALES[month]


def search_kb(query: str) -> str:
    """Search a tiny mock knowledge base."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query is required")
    knowledge = {
        "refund": "Refunds are processed within 5-7 business days.",
        "leave": "Employees receive 18 days of annual leave.",
        "sales": "Monthly sales are stored in the sales database.",
    }
    lowered = query.lower()
    for key, value in knowledge.items():
        if key in lowered:
            return value
    return "No matching knowledge-base article was found."


def _safe_calculate_node(node: ast.AST) -> float:
    """Evaluate only numeric constants and a small allow-list of arithmetic operators."""
    binary_ops = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
        ast.Mod: operator.mod,
        ast.FloorDiv: operator.floordiv,
    }
    unary_ops = {ast.UAdd: operator.pos, ast.USub: operator.neg}

    if isinstance(node, ast.Expression):
        return _safe_calculate_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in binary_ops:
        left = _safe_calculate_node(node.left)
        right = _safe_calculate_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 10:
            raise ValueError("exponent is too large")
        return binary_ops[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in unary_ops:
        return unary_ops[type(node.op)](_safe_calculate_node(node.operand))
    raise ValueError("unsupported expression; only basic arithmetic is allowed")


def calculate(expression: str) -> float:
    """Safely calculate arithmetic without eval()."""
    if not isinstance(expression, str) or not expression.strip():
        raise ValueError("expression is required")
    try:
        parsed = ast.parse(expression, mode="eval")
        result = _safe_calculate_node(parsed)
    except (SyntaxError, ZeroDivisionError, OverflowError) as exc:
        raise ValueError(f"invalid calculation: {exc}") from exc
    if not isinstance(result, (int, float)) or abs(result) > 10**15:
        raise ValueError("calculation result is outside the allowed range")
    return result


def draft_email(to: str, subject: str, body: str) -> str:
    """Create a mock email draft; does not send anything."""
    for name, value in (("to", to), ("subject", subject), ("body", body)):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} is required")
    return f"Draft created for {to} | Subject: {subject}"


# Tool registry: tool name -> function
TOOL_REGISTRY: dict[str, Callable[..., Any]] = {
    "get_sales": get_sales,
    "search_kb": search_kb,
    "calculate": calculate,
    "draft_email": draft_email,
}

# Bonus: approval metadata kept separately from callable functions.
TOOL_APPROVAL = {
    "get_sales": False,
    "search_kb": False,
    "calculate": False,
    "draft_email": True,  # email drafting is an external-facing action
}

TOOL_ARGUMENTS = {
    "get_sales": ["month"],
    "search_kb": ["query"],
    "calculate": ["expression"],
    "draft_email": ["to", "subject", "body"],
}


def execute_tool(name: str, args: dict[str, Any]) -> Any:
    """Validate a tool call, then execute it."""
    if name not in TOOL_REGISTRY:
        raise ValueError(f"unknown tool: {name}")
    if not isinstance(args, dict):
        raise ValueError("tool arguments must be a dictionary")
    missing = [arg for arg in TOOL_ARGUMENTS[name] if arg not in args]
    if missing:
        raise ValueError(f"missing required argument(s) for {name}: {', '.join(missing)}")
    extra = [arg for arg in args if arg not in TOOL_ARGUMENTS[name]]
    if extra:
        raise ValueError(f"unexpected argument(s) for {name}: {', '.join(extra)}")
    return TOOL_REGISTRY[name](**args)


def tool_descriptions() -> list[dict[str, Any]]:
    """Return JSON-schema-style descriptions suitable for an LLM tools parameter."""
    descriptions = {
        "get_sales": ("Get total sales for a month.", {"month": {"type": "string", "description": "Month name, e.g. March"}}),
        "search_kb": ("Search the company knowledge base.", {"query": {"type": "string"}}),
        "calculate": ("Evaluate a basic arithmetic expression safely.", {"expression": {"type": "string"}}),
        "draft_email": ("Create an email draft. Does not send it.", {
            "to": {"type": "string"}, "subject": {"type": "string"}, "body": {"type": "string"}
        }),
    }
    result = []
    for name, (description, properties) in descriptions.items():
        result.append({
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": TOOL_ARGUMENTS[name],
                    "additionalProperties": False,
                },
            },
            "requires_approval": TOOL_APPROVAL[name],
        })
    return result


# ------------------------------- ReAct mock LLM ------------------------------

class MockLLM:
    """Deterministic LLM substitute for reproducible classroom output."""

    def __init__(self, mode: str):
        self.mode = mode
        self.call_index = 0

    def respond(self, goal: str, messages: list[dict[str, str]]) -> dict[str, Any]:
        self.call_index += 1
        if self.mode == "sales":
            if self.call_index == 1:
                return {
                    "thought": "I need the March sales total first.",
                    "action": {"tool": "get_sales", "args": {"month": "March"}},
                }
            if self.call_index == 2:
                return {
                    "thought": "Now I can calculate 12% of the sales total.",
                    "action": {"tool": "calculate", "args": {"expression": "482000*0.12"}},
                }
            return {
                "thought": "Both values are available, so I can answer.",
                "final": "March sales were 482000 and 12% of that is 57840.",
            }
        if self.mode == "impossible":
            # Deliberately repeats a valid action, demonstrating iteration protection.
            return {
                "thought": "I still need more information, so I will search the knowledge base again.",
                "action": {"tool": "search_kb", "args": {"query": "unknown topic"}},
            }
        if self.mode == "email":
            if self.call_index == 1:
                return {"thought": "First, retrieve last month's sales.", "action": {"tool": "get_sales", "args": {"month": "November"}}}
            if self.call_index == 2:
                return {"thought": "Next, prepare a concise summary email.", "action": {"tool": "draft_email", "args": {
                    "to": "manager@example.com",
                    "subject": "Last Month Sales Summary",
                    "body": "Total sales for November were 530000.",
                }}}
            return {"thought": "The email draft is ready.", "final": "November sales were 530000. The email draft was created for manager@example.com."}
        return {"thought": "No plan is available.", "final": "I could not complete the task."}


# ------------------------------- Agent loop ----------------------------------

def run_agent(goal: str, mode: str = "sales", token_budget: int = TOKEN_BUDGET) -> dict[str, Any]:
    """Run observe -> decide -> act -> observe until final, error, or a limit."""
    state: dict[str, Any] = {
        "goal": goal,
        "messages": [{"role": "user", "content": goal}],
        "steps": [],
        "tokens_used": 0,
        "status": "running",
    }
    llm = MockLLM(mode)

    for iteration in range(1, MAX_ITERATIONS + 1):
        if state["tokens_used"] >= token_budget:
            state["status"] = "budget_exceeded"
            print(f"Stopped: token budget exceeded ({state['tokens_used']}/{token_budget}).")
            break

        # A real implementation would send state['messages'] and tool_descriptions()
        # to an LLM API here. The mock returns the same structured response.
        response = llm.respond(goal, state["messages"])
        state["tokens_used"] += 100
        thought = response.get("thought", "")
        print(f"Thought: {thought}")

        if "final" in response:
            final_answer = response["final"]
            state["messages"].append({"role": "assistant", "content": f"{FINAL_ANSWER_MARKER}: {final_answer}"})
            state["steps"].append({
                "step": iteration, "tool": "Final Answer", "duration_seconds": 0.0,
                "tokens": 100, "observation": final_answer,
            })
            state["status"] = "completed"
            print(f"Final Answer: {final_answer}")
            break

        action = response.get("action")
        if not isinstance(action, dict) or "tool" not in action or "args" not in action:
            state["status"] = ERROR_STOP
            print("Stopped: unrecoverable error - malformed LLM response.")
            break

        tool_name, args = action["tool"], action["args"]
        print(f"Action: {tool_name}({json.dumps(args, ensure_ascii=False)})")
        started = time.perf_counter()
        try:
            observation = execute_tool(tool_name, args)
        except Exception as exc:
            state["status"] = ERROR_STOP
            observation = f"ERROR: {exc}"
            elapsed = time.perf_counter() - started
            state["steps"].append({
                "step": iteration, "tool": tool_name, "duration_seconds": round(elapsed, 6),
                "tokens": 100, "observation": observation,
            })
            print(f"Observation: {observation}")
            print("Stopped: unrecoverable error.")
            break

        elapsed = time.perf_counter() - started
        state["steps"].append({
            "step": iteration, "tool": tool_name, "duration_seconds": round(elapsed, 6),
            "tokens": 100, "observation": observation,
        })
        state["messages"].append({"role": "assistant", "content": f"Action: {tool_name} {json.dumps(args)}"})
        state["messages"].append({"role": "tool", "content": str(observation)})
        print(f"Observation: {observation}")

        if iteration == MAX_ITERATIONS:
            state["status"] = "iteration_limit"
            print(f"Stopped: maximum iteration limit ({MAX_ITERATIONS}) reached.")
    else:
        state["status"] = "iteration_limit"

    if state["status"] == "running":
        state["status"] = "iteration_limit"
    return state


def save_and_reload_state(state: dict[str, Any], path: Path = STATE_FILE) -> dict[str, Any]:
    """Persist a completed run as JSON and reload it."""
    path.write_text(json.dumps(state, indent=2), encoding="utf-8")
    return json.loads(path.read_text(encoding="utf-8"))


def print_state(state: dict[str, Any]) -> None:
    print(json.dumps(state, indent=2, ensure_ascii=False))


def test_tools() -> None:
    print("=== DIRECT TOOL TESTS ===")
    print("get_sales('March') ->", execute_tool("get_sales", {"month": "March"}))
    print("search_kb('refund policy') ->", execute_tool("search_kb", {"query": "refund policy"}))
    print("calculate('482000*0.12') ->", execute_tool("calculate", {"expression": "482000*0.12"}))
    print("draft_email(...) ->", execute_tool("draft_email", {
        "to": "manager@example.com", "subject": "Sales", "body": "Sales summary"
    }))
    try:
        execute_tool("delete_everything", {})
    except ValueError as exc:
        print("execute_tool('delete_everything', {}) -> Error:", exc)
    try:
        execute_tool("get_sales", {})
    except ValueError as exc:
        print("execute_tool('get_sales', {}) -> Error:", exc)
    try:
        calculate("__import__('os').system('echo unsafe')")
    except ValueError as exc:
        print("calculate(unsafe_expression) -> Error:", exc)


def print_bonus_summary(state: dict[str, Any]) -> None:
    print("\nStep | Tool | Duration (seconds) | Tokens")
    print("-----|------|-------------------|-------")
    for step in state["steps"]:
        print(f"{step['step']} | {step['tool']} | {step['duration_seconds']:.6f} | {step['tokens']}")


def main() -> None:
    print("WEEK 8 - DAY 1: AI AGENTS + CAPSTONE")
    print("\nMAX_ITERATIONS =", MAX_ITERATIONS)
    print("Tool schemas:")
    print(json.dumps(tool_descriptions(), indent=2))

    test_tools()

    print("\n=== AGENT RUN 1: SALES AND 12% ===")
    sales_state = run_agent("What were total sales in March, and what is 12% of that?", mode="sales")
    print("\nFinal state of Run 1:")
    print_state(sales_state)
    reloaded = save_and_reload_state(sales_state)
    print("\nState saved and reloaded. Status:", reloaded["status"])
    print_bonus_summary(sales_state)

    print("\n=== AGENT RUN 2: ITERATION LIMIT ===")
    limit_state = run_agent("Find information that is not available in the tools.", mode="impossible")
    print("\nFinal state of Run 2:")
    print_state(limit_state)
    print_bonus_summary(limit_state)

    print("\n=== EMAIL TASK DEMONSTRATION ===")
    email_state = run_agent("Find last month's sales and email the summary to the manager.", mode="email")
    print("Email task status:", email_state["status"])


if __name__ == "__main__":
    main()
