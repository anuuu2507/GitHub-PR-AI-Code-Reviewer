
import json
import os
import re
from typing import TypedDict, Callable

from openai import OpenAI
from langgraph.graph import END, StateGraph


# --------------------------------------------------
# OLLAMA CONFIGURATION
# --------------------------------------------------

client = OpenAI(
    base_url=os.getenv(
        "OLLAMA_BASE_URL",
        "http://host.docker.internal:11434/v1",
    ),
    api_key=os.getenv("OLLAMA_API_KEY", "ollama"),
    timeout=300,
    max_retries=2,
)

MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5-coder:3b")


# --------------------------------------------------
# AGENT PROMPTS
# --------------------------------------------------

PROMPTS = {
    "static_analysis": (
        "You are a precise static analysis reviewer. "
        "Review the supplied git diff for genuine complexity, "
        "unused variables, and poor naming issues. "
        "Only report issues supported by the available code. "
        "A variable used in a return statement, expression, "
        "assignment, or function call is not unused. "
        "Never report a variable as unused merely because it "
        "appears only once in the diff. "
        "Do not report imports, functions, classes, or variables "
        "as unused when complete file context is unavailable. "
        "Do not invent findings. "
        "If uncertain, return no finding. "
        "Use exact file paths and changed line numbers. "
        "Return only a JSON array. Each item must contain: "
        "file, line, severity, message."
    ),

    "security": (
        "You are a careful application security reviewer. "
        "Review the supplied git diff for genuine security "
        "vulnerabilities, including SQL injection, command "
        "injection, authentication flaws, authorization flaws, "
        "and exposed credentials. "
        "Treat direct concatenation of user-controlled input "
        "into SQL as a SQL injection vulnerability. "
        "Do not classify ordinary configuration values, "
        "model names, localhost URLs, or placeholder API keys "
        "as leaked secrets. "
        "The value 'ollama' is a placeholder API key, not a secret. "
        "Only report actual credentials when there is evidence "
        "they are real. "
        "Do not invent vulnerabilities. "
        "Use exact file paths and changed line numbers. "
        "Return only a JSON array. Each item must contain: "
        "file, line, severity, message."
    ),

    "architecture": (
        "You are a careful software architecture reviewer. "
        "Review the supplied git diff for genuine separation "
        "of concerns problems, missing error handling, and "
        "improper dependency usage. "
        "Do not report names as undefined merely because their "
        "definitions are outside the supplied diff. "
        "Do not report missing error handling without identifying "
        "a realistic failure scenario. "
        "Do not invent dependencies or missing definitions. "
        "Avoid duplicate findings describing the same issue. "
        "If uncertain, return no finding. "
        "Use exact file paths and changed line numbers. "
        "Return only a JSON array. Each item must contain: "
        "file, line, severity, message."
    ),
}


# --------------------------------------------------
# FINDING MERGER
# --------------------------------------------------

def merge_findings(existing: list, incoming: list) -> list:

    merged = []
    seen = set()

    for finding in (existing or []) + (incoming or []):

        key = (
            finding.get("file"),
            finding.get("line"),
            finding.get("agent"),
            finding.get("message", "").strip().lower(),
        )

        if key not in seen:
            seen.add(key)
            merged.append(finding)

    return merged


# --------------------------------------------------
# JSON RESPONSE PARSER
# --------------------------------------------------

def parse_json_response(raw: str) -> list:

    if not raw or not raw.strip():
        raise ValueError("AI returned an empty response")

    raw = raw.strip()

    match = re.search(
        r"```(?:json)?\s*([\s\S]*?)```",
        raw,
        re.IGNORECASE,
    )

    if match:
        raw = match.group(1).strip()

    try:
        result = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(
            "AI returned invalid JSON"
        ) from exc

    if not isinstance(result, list):
        raise ValueError(
            "AI response must be a JSON array"
        )

    validated = []

    for item in result:

        if not isinstance(item, dict):
            continue

        severity = str(
            item.get("severity", "info")
        ).lower()

        message = item.get("message")
        file = item.get("file")
        line = item.get("line")

        if severity not in ("info", "warning", "error"):
            continue

        if not isinstance(message, str) or not message.strip():
            continue

        if not isinstance(file, str) or not file.strip():
            continue

        try:
            line = int(line) if line is not None else None
        except (ValueError, TypeError):
            line = None

        if line is not None and line < 1:
            line = None

        # Ignore the known Ollama placeholder-key false positive.
        if (
            "ollama" in message.lower()
            and any(
                word in message.lower()
                for word in ("hardcoded secret", "api key", "credential")
            )
        ):
            continue

        validated.append({
            "file": file.strip(),
            "line": line,
            "severity": severity,
            "message": message.strip(),
        })

    return validated


# --------------------------------------------------
# DETERMINISTIC SQL INJECTION DETECTION
# --------------------------------------------------

def detect_sql_injection(diff: str) -> list:
    """
    Detect certain SQL queries constructed using string
    concatenation on added Python lines in a unified diff.

    This is a targeted heuristic, not a complete security scanner.
    """

    findings = []

    current_file = None
    new_line = 0

    sql_pattern = re.compile(
        r"\b(SELECT|INSERT|UPDATE|DELETE)\b",
        re.IGNORECASE,
    )

    concat_pattern = re.compile(
        r"""["']\s*\+\s*[A-Za-z_]\w*"""
    )

    for line in diff.splitlines():

        if line.startswith("+++ b/"):
            current_file = line[6:]
            continue

        if line.startswith("@@"):

            match = re.search(
                r"\+(\d+)(?:,\d+)?",
                line,
            )

            if match:
                new_line = int(match.group(1))

            continue

        if line.startswith("+") and not line.startswith("+++"):

            code = line[1:]

            if (
                current_file
                and current_file.endswith((".py", ".pyw"))
                and sql_pattern.search(code)
                and concat_pattern.search(code)
            ):

                findings.append({
                    "file": current_file,
                    "line": new_line,
                    "severity": "error",
                    "message": (
                        "Potential SQL injection: SQL query is "
                        "constructed using string concatenation. "
                        "Use parameterized queries instead."
                    ),
                    "agent": "security",
                })

            new_line += 1

        elif line.startswith("-") and not line.startswith("---"):
            continue

        elif line.startswith(" "):
            new_line += 1

    return findings


# --------------------------------------------------
# LANGGRAPH STATE
# --------------------------------------------------

class GraphState(TypedDict):
    diff: str
    patterns: list[str]
    findings: list[dict]


# --------------------------------------------------
# AGENT NODE FACTORY
# --------------------------------------------------

def make_node(
    agent_name: str,
    get_prompt: str | Callable,
):

    def node(state: GraphState) -> dict:

        prompt = (
            get_prompt(state)
            if callable(get_prompt)
            else get_prompt
        )

        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {
                    "role": "system",
                    "content": prompt,
                },
                {
                    "role": "user",
                    "content": (
                        "Analyze this git diff carefully. "
                        "Do not assume unchanged code is absent. "
                        "Return only valid JSON.\n\n"
                        + state["diff"]
                    ),
                },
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

        # Add deterministic SQL injection findings.
        if agent_name == "security":

            findings.extend(
                detect_sql_injection(state["diff"])
            )

        return {
            "findings": merge_findings(
                state.get("findings", []),
                findings,
            )
        }

    return node


# --------------------------------------------------
# STYLE AGENT PROMPT
# --------------------------------------------------

def _style_prompt(state: GraphState) -> str:

    patterns_str = (
        "\n".join(state.get("patterns", []))
        if state.get("patterns")
        else "None"
    )

    return (
        "You are a careful Python and software code style reviewer. "
        "Review the supplied git diff for meaningful formatting, "
        "readability, naming, and consistency problems. "
        "Do not report subjective preferences as errors. "
        "Do not report missing docstrings unless they materially "
        "affect maintainability or violate a clear project convention. "
        "Do not recommend f-strings for SQL queries containing "
        "user-controlled values. Parameterized SQL queries are safer. "
        "SQL injection is a security issue, not a style issue. "
        "Avoid duplicate findings. "
        "Use exact file paths and changed line numbers. "
        "If no meaningful issue exists, return an empty array. "
        f"Common team patterns:\n{patterns_str}\n"
        "Return only a JSON array. Each item must contain: "
        "file, line, severity, message."
    )


# --------------------------------------------------
# BUILD SEQUENTIAL LANGGRAPH
# --------------------------------------------------

def build_graph():

    builder = StateGraph(GraphState)

    builder.add_node(
        "static_analysis",
        make_node(
            "static_analysis",
            PROMPTS["static_analysis"],
        ),
    )

    builder.add_node(
        "security",
        make_node(
            "security",
            PROMPTS["security"],
        ),
    )

    builder.add_node(
        "style",
        make_node(
            "style",
            _style_prompt,
        ),
    )

    builder.add_node(
        "architecture",
        make_node(
            "architecture",
            PROMPTS["architecture"],
        ),
    )

    # Sequential execution avoids parallel Ollama requests.
    builder.add_edge("static_analysis", "security")
    builder.add_edge("security", "style")
    builder.add_edge("style", "architecture")
    builder.add_edge("architecture", END)

    builder.set_entry_point("static_analysis")

    return builder.compile()
