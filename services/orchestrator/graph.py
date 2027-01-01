
import json
import re
import os
from typing import Annotated, TypedDict

from openai import OpenAI
from langgraph.constants import Send
from langgraph.graph import END, StateGraph


client = OpenAI(
    base_url=os.getenv(
        "OLLAMA_BASE_URL",
        "http://host.docker.internal:11434/v1"
    ),
    api_key="ollama",
    timeout=120,
    max_retries=2,
)

MODEL = "qwen2.5-coder:3b"


PROMPTS = {
    "static_analysis": (
    "You are a careful static analysis tool. Review this git diff "
    "for code complexity issues, genuinely unused variables, "
    "and poor naming. "
    "Before reporting an unused variable, check every occurrence "
    "of that variable in the complete available function or code. "
    "A variable is NOT unused if it is referenced in an expression, "
    "function call, return statement, or other executable code. "
    "Never report a variable as unused merely because it is used "
    "only once. If the diff does not provide enough context, do not "
    "report the issue. Avoid speculative findings. "
    "Return only a JSON array. Each item must have keys: "
    "file, line, severity (info/warning/error), message."
),
    "security": (
        "You are a security scanner. Review this git diff for OWASP "
        "Top 10 vulnerabilities, hardcoded secrets, and SQL injection "
        "risks. Return only a JSON array. Each item must have keys: "
        "file, line, severity, message."
    ),
    "architecture": (
        "You are an architecture reviewer. Review this git diff for "
        "separation of concerns violations, missing error handling, "
        "and improper dependency usage. Return only a JSON array. "
        "Each item must have keys: file, line, severity, message."
    ),
}


def merge_findings(existing: list, incoming: list) -> list:
    merged = []
    seen = set()

    for finding in (existing or []) + (incoming or []):
        key = (
            finding.get("file"),
            finding.get("line"),
            finding.get("agent"),
            finding.get("message"),
        )

        if key not in seen:
            seen.add(key)
            merged.append(finding)

    return merged


def parse_json_response(raw: str) -> list:
    if not raw:
        raise ValueError("AI returned an empty response")

    raw = raw.strip()

    match = re.search(r"```(?:json)?\s*([\s\S]*?)```", raw)

    if match:
        raw = match.group(1).strip()

    try:
        result = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError("AI returned invalid JSON") from exc

    if not isinstance(result, list):
        raise ValueError("AI response must be a JSON array")

    validated = []

    for item in result:
        if not isinstance(item, dict):
            continue

        severity = str(item.get("severity", "info")).lower()
        message = item.get("message")
        file = item.get("file")
        line = item.get("line")

        if severity not in ("info", "warning", "error"):
            continue

        if not isinstance(message, str) or not message.strip():
            continue

        if not isinstance(file, str):
            file = None

        try:
            line = int(line) if line is not None else None
        except (ValueError, TypeError):
            line = None

        if line is not None and line < 1:
            line = None

        validated.append({
            "file": file,
            "line": line,
            "severity": severity,
            "message": message.strip(),
        })

    return validated


class GraphState(TypedDict):
    diff: str
    patterns: list[str]
    findings: Annotated[list[dict], merge_findings]


def make_node(agent_name: str, get_prompt):

    def node(state: GraphState) -> dict:
        prompt = (
            get_prompt(state)
            if callable(get_prompt)
            else get_prompt
        )

        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": prompt},
                {"role": "user", "content": state["diff"]},
            ],
            temperature=0.1,
        )

        raw = response.choices[0].message.content or ""
        items = parse_json_response(raw)

        findings = []

        for item in items:
            finding = item.copy()
            finding["agent"] = agent_name
            findings.append(finding)

        return {"findings": findings}

    return node


def _style_prompt(state: GraphState) -> str:
    patterns_str = (
        "\n".join(state["patterns"])
        if state["patterns"]
        else "None"
    )

    return (
        "You are a code style reviewer. Review this git diff for "
        "formatting, readability, and consistency issues. "
        f"Common patterns this team has had before: {patterns_str}. "
        "Return only a JSON array. Each item must have keys: "
        "file, line, severity, message."
    )


def merge_node(state: GraphState) -> dict:
    return {}


def fan_out(state: GraphState):
    return [
        Send("static_analysis", state),
        Send("security", state),
        Send("style", state),
        Send("architecture", state),
    ]


def build_graph():

    builder = StateGraph(GraphState)

    builder.add_node(
        "static_analysis",
        make_node("static_analysis", PROMPTS["static_analysis"]),
    )

    builder.add_node(
        "security",
        make_node("security", PROMPTS["security"]),
    )

    builder.add_node(
        "style",
        make_node("style", _style_prompt),
    )

    builder.add_node(
        "architecture",
        make_node("architecture", PROMPTS["architecture"]),
    )

    builder.add_node("merge", merge_node)

    builder.set_conditional_entry_point(fan_out)

    for name in (
        "static_analysis",
        "security",
        "style",
        "architecture",
    ):
        builder.add_edge(name, "merge")

    builder.add_edge("merge", END)

    return builder.compile()
