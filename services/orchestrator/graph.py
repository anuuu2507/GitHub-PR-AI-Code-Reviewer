
import json
import os
import re
from typing import Callable, TypedDict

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

COMMON_RULES = (
    "You are reviewing a git diff, not a complete source repository. "
    "Only report a defect that is directly supported by changed code. "
    "Never assume unchanged code, imports, functions, or definitions "
    "are missing. Never report undefined symbols based only on a diff. "
    "Never report a variable as unused because it appears only once "
    "in the diff. Do not invent issues. "
    "Report only an actual added or modified line. "
    "The line number must be the new-file line number shown in the diff. "
    "Use the exact file path from the diff. "
    "If uncertain, return an empty JSON array. "
    "Return only a JSON array. Each item must contain "
    "file, line, severity, and message."
)

PROMPTS = {
    "static_analysis": (
        "You are a precise static analysis reviewer. "
        + COMMON_RULES
        + " Focus on genuine logic errors, excessive complexity, "
        "and clearly problematic naming. "
        "Do not report unused imports, functions, classes, or variables "
        "without complete file context."
    ),

    "security": (
        "You are an application security reviewer. "
        + COMMON_RULES
        + " Look for SQL injection, command injection, authentication "
        "and authorization flaws, unsafe deserialization, and exposed "
        "real credentials. "
        "Direct concatenation of user-controlled input into SQL is "
        "a security vulnerability. "
        "Do not classify localhost URLs, model names, placeholder "
        "API keys, or the value 'ollama' as leaked credentials. "
        "Do not report a vulnerability without identifying the "
        "relevant changed code and realistic attack scenario."
    ),

    "architecture": (
        "You are a careful software architecture reviewer. "
        + COMMON_RULES
        + " Focus on genuine separation-of-concerns problems, "
        "realistic missing error handling, and improper dependency "
        "usage. "
        "Do not report missing imports, undefined names, or missing "
        "definitions when full-file context is unavailable. "
        "Do not report generic suggestions as defects."
    ),
}


# --------------------------------------------------
# DIFF PARSER
# --------------------------------------------------

def extract_changed_lines(diff: str) -> dict:
    """
    Extract added or modified lines and their new-file line numbers.
    Deleted lines are excluded.
    """

    changed = {}
    current_file = None
    new_line = 0

    for raw_line in diff.splitlines():

        if raw_line.startswith("+++ b/"):
            current_file = raw_line[6:]
            changed.setdefault(current_file, {})
            continue

        if raw_line.startswith("+++"):
            continue

        if raw_line.startswith("---"):
            continue

        if raw_line.startswith("@@"):
            match = re.search(
                r"\+(\d+)(?:,(\d+))?",
                raw_line,
            )

            if match:
                new_line = int(match.group(1))

            continue

        if raw_line.startswith("\\"):
            continue

        if raw_line.startswith("+"):
            if current_file:
                changed.setdefault(current_file, {})[
                    new_line
                ] = raw_line[1:]

            new_line += 1

        elif raw_line.startswith("-"):
            continue

        elif raw_line.startswith(" "):
            new_line += 1

    return changed


# --------------------------------------------------
# FINDING VALIDATION
# --------------------------------------------------

def normalize_file_path(path: str) -> str:
    return path.replace("\\", "/").strip().removeprefix("./")


def validate_findings(
    findings: list,
    changed_lines: dict,
) -> list:
    """
    Accept findings only when their file and line point to
    an actual added or modified line in the diff.
    """

    validated = []

    normalized_files = {
        normalize_file_path(path): lines
        for path, lines in changed_lines.items()
    }

    for finding in findings:

        file_path = finding.get("file")
        line_number = finding.get("line")

        if not isinstance(file_path, str):
            continue

        if not isinstance(line_number, int):
            continue

        file_path = normalize_file_path(file_path)

        file_lines = normalized_files.get(file_path)

        if file_lines is None:
            continue

        if line_number not in file_lines:
            continue

        message = finding.get("message", "").strip()

        if not message:
            continue

        validated.append({
            "file": file_path,
            "line": line_number,
            "severity": finding.get("severity", "info"),
            "message": message,
            "agent": finding.get("agent", "unknown"),
        })

    return validated


# --------------------------------------------------
# FINDING MERGER
# --------------------------------------------------

def merge_findings(existing: list, incoming: list) -> list:
    """
    Deduplicate findings across agents.
    """

    merged = []
    seen = set()

    for finding in (existing or []) + (incoming or []):

        message = re.sub(
            r"\s+",
            " ",
            finding.get("message", "").strip().lower(),
        )

        key = (
            normalize_file_path(finding.get("file", "")),
            finding.get("line"),
            message,
        )

        if key in seen:
            continue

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
        raise ValueError("AI returned invalid JSON") from exc

    if not isinstance(result, list):
        raise ValueError("AI response must be a JSON array")

    validated = []

    for item in result:

        if not isinstance(item, dict):
            continue

        severity = str(
            item.get("severity", "info")
        ).lower()

        message = item.get("message")
        file_path = item.get("file")
        line = item.get("line")

        if severity not in ("info", "warning", "error"):
            continue

        if not isinstance(message, str) or not message.strip():
            continue

        if not isinstance(file_path, str) or not file_path.strip():
            continue

        try:
            line = int(line)
        except (ValueError, TypeError):
            continue

        if line < 1:
            continue

        # Ignore the known Ollama placeholder-key false positive.
        lower_message = message.lower()

        if (
            "ollama" in lower_message
            and any(
                word in lower_message
                for word in (
                    "hardcoded secret",
                    "api key",
                    "credential",
                )
            )
        ):
            continue

        validated.append({
            "file": file_path.strip(),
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
    Detect simple SQL string concatenation patterns on added
    Python lines. This is a targeted heuristic, not a full
    taint-analysis engine.
    """

    findings = []
    changed_lines = extract_changed_lines(diff)

    sql_literal = re.compile(
        r"""["'][^"']*\b(SELECT|INSERT|UPDATE|DELETE)\b[^"']*["']""",
        re.IGNORECASE,
    )

    concatenation = re.compile(
        r"""(?:\+\s*[A-Za-z_]\w*|[A-Za-z_]\w*\s*\+)"""
    )

    execution_call = re.compile(
        r"\b(?:execute|executemany)\s*\(",
        re.IGNORECASE,
    )

    for file_path, lines in changed_lines.items():

        if not file_path.endswith((".py", ".pyw")):
            continue

        for line_number, code in lines.items():

            if not sql_literal.search(code):
                continue

            if not concatenation.search(code):
                continue

            if not execution_call.search(code):
                continue

            findings.append({
                "file": file_path,
                "line": line_number,
                "severity": "error",
                "message": (
                    "Potential SQL injection: SQL statement appears "
                    "to use string concatenation before execution. "
                    "Use parameterized SQL queries instead."
                ),
                "agent": "security",
            })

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

        diff = state["diff"]
        changed_lines = extract_changed_lines(diff)

        prompt = (
            get_prompt(state)
            if callable(get_prompt)
            else get_prompt
        )

        print(
            f"[{agent_name}] Starting Ollama request. "
            f"Diff length: {len(diff)} characters",
            flush=True,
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
                        "Analyze the following unified git diff. "
                        "Only report issues on added or modified lines. "
                        "Use the exact new-file line numbers. "
                        "Do not infer missing code from the diff. "
                        "Return only valid JSON.\n\n"
                        + diff
                    ),
                },
            ],
            temperature=0.1,
            max_tokens=1200,
        )

        raw = response.choices[0].message.content or ""

        # Diagnostic information for Ollama response debugging.
        print(
            f"[{agent_name}] finish_reason="
            f"{response.choices[0].finish_reason}, "
            f"response_length={len(raw)}",
            flush=True,
        )

        items = parse_json_response(raw)

        findings = []

        for item in items:
            finding = item.copy()
            finding["agent"] = agent_name
            findings.append(finding)

        # Apply strict changed-file and changed-line validation.
        findings = validate_findings(
            findings,
            changed_lines,
        )

        # Add deterministic security findings.
        if agent_name == "security":
            findings.extend(
                detect_sql_injection(diff)
            )

        print(
            f"[{agent_name}] Validated findings: {len(findings)}",
            flush=True,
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
        + COMMON_RULES
        + " Focus on meaningful readability, naming, formatting, "
        "and consistency problems. "
        "Do not report subjective preferences as errors. "
        "Do not report missing docstrings unless they materially "
        "affect maintainability or violate a known project convention. "
        "Never recommend f-strings or string concatenation for SQL "
        "queries containing user-controlled values. "
        "Parameterized SQL is safer. "
        "SQL injection is a security issue, not a style issue. "
        f"\nCommon team patterns:\n{patterns_str}"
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
