
import json
import os
import re
from typing import Callable, TypedDict

from openai import OpenAI
from langgraph.graph import END, StateGraph


# ==================================================
# OLLAMA CONFIGURATION
# ==================================================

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

MAX_DIFF_CHARS = int(
    os.getenv("OLLAMA_MAX_DIFF_CHARS", "9000")
)


# ==================================================
# COMMON REVIEW RULES
# ==================================================

COMMON_RULES = """
You are reviewing a unified Git diff.

STRICT RULES:
1. Report only genuine defects supported by changed code.
2. Only report issues on added or modified lines.
3. Never assume unchanged code, imports or definitions are missing.
4. Never invent vulnerabilities or defects.
5. Use exact file paths from the diff.
6. Use new-file line numbers from the diff.
7. If uncertain, do not report the issue.
8. Return a JSON object with this exact structure:

{
  "findings": [
    {
      "file": "path/to/file.py",
      "line": 10,
      "severity": "error",
      "message": "Clear explanation of the defect"
    }
  ]
}

If no genuine issues exist, return:
{"findings": []}

Do not include markdown or explanations outside JSON.
"""


PROMPTS = {
    "static_analysis": (
        "You are a precise static analysis reviewer. "
        + COMMON_RULES
        + """
Focus on:
- Logic errors
- Incorrect conditions
- Incorrect calculations
- Potential runtime errors
- Clearly problematic complexity

Do not report unused imports or variables without full-file context.
"""
    ),

    "security": (
        "You are an application security reviewer. "
        + COMMON_RULES
        + """
Focus on:
- SQL injection
- Command injection
- Authentication flaws
- Authorization flaws
- Unsafe deserialization
- Exposed real credentials
- Insecure handling of user input

Do not classify localhost URLs, model names, placeholder API keys,
or the value 'ollama' as leaked credentials.

Identify a realistic attack scenario before reporting a vulnerability.
"""
    ),

    "architecture": (
        "You are a careful software architecture reviewer. "
        + COMMON_RULES
        + """
Focus on:
- Separation of concerns
- Dependency misuse
- Incorrect service boundaries
- Missing error handling when it creates a real defect
- Reliability and maintainability problems

Do not report generic improvement suggestions as defects.
"""
    ),
}


# ==================================================
# DIFF PARSER
# ==================================================

def extract_changed_lines(diff: str) -> dict:
    """
    Extract added lines and their new-file line numbers.
    """

    changed = {}
    current_file = None
    new_line = 0

    for raw_line in diff.splitlines():

        if raw_line.startswith("+++ b/"):
            current_file = raw_line[6:]
            changed.setdefault(current_file, {})
            continue

        if raw_line.startswith(("+++", "---")):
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


# ==================================================
# FILE PATH NORMALIZATION
# ==================================================

def normalize_file_path(path: str) -> str:

    return (
        path.replace("\\", "/")
        .strip()
        .removeprefix("./")
    )


# ==================================================
# FILE-AWARE DIFF CHUNKING
# ==================================================

def split_diff_into_chunks(
    diff: str,
    max_chars: int = MAX_DIFF_CHARS,
) -> list[str]:
    """
    Split a unified diff into chunks without dropping files.

    File headers and hunk headers are preserved.
    Large hunks are split by lines while maintaining
    their original unified-diff line numbers.
    """

    if not diff.strip():
        return []

    sections = re.split(
        r"(?=^diff --git )",
        diff,
        flags=re.MULTILINE,
    )

    chunks = []
    current_chunk = ""

    for section in sections:

        if not section.strip():
            continue

        if len(section) <= max_chars:

            if (
                current_chunk
                and len(current_chunk) + len(section) > max_chars
            ):
                chunks.append(current_chunk)
                current_chunk = section
            else:
                current_chunk += section

            continue

        if current_chunk:
            chunks.append(current_chunk)
            current_chunk = ""

        lines = section.splitlines(keepends=True)

        file_header = []
        hunks = []
        current_hunk = []

        for line in lines:

            if line.startswith("@@"):

                if current_hunk:
                    hunks.append(current_hunk)

                current_hunk = [line]

            elif current_hunk:
                current_hunk.append(line)

            else:
                file_header.append(line)

        if current_hunk:
            hunks.append(current_hunk)

        prefix = "".join(file_header)

        for hunk in hunks:

            hunk_header = hunk[0]
            hunk_lines = hunk[1:]

            match = re.search(
                r"@@ -(\d+)(?:,(\d+))? "
                r"\+(\d+)(?:,(\d+))? @@",
                hunk_header,
            )

            if not match:
                complete_hunk = hunk_header + "".join(hunk_lines)
                candidate = prefix + complete_hunk

                if current_chunk and (
                    len(current_chunk) + len(candidate) > max_chars
                ):
                    chunks.append(current_chunk)
                    current_chunk = ""

                current_chunk += candidate
                continue

            old_start = int(match.group(1))
            old_count = int(match.group(2) or 1)
            new_start = int(match.group(3))
            new_count = int(match.group(4) or 1)

            old_line = old_start
            new_line = new_start

            segment = []
            segment_old_count = 0
            segment_new_count = 0
            segment_old_start = old_line
            segment_new_start = new_line

            def flush_segment():
                nonlocal segment
                nonlocal segment_old_count
                nonlocal segment_new_count
                nonlocal segment_old_start
                nonlocal segment_new_start
                nonlocal current_chunk

                if not segment:
                    return

                new_header = (
                    f"@@ -{segment_old_start},{segment_old_count} "
                    f"+{segment_new_start},{segment_new_count} @@\n"
                )

                candidate = prefix + new_header + "".join(segment)

                if (
                    current_chunk
                    and len(current_chunk) + len(candidate) > max_chars
                ):
                    chunks.append(current_chunk)
                    current_chunk = ""

                if (
                    not current_chunk
                    and len(candidate) > max_chars
                ):
                    print(
                        "[DIFF CHUNK] Oversized individual diff section: "
                        f"{len(candidate)} characters",
                        flush=True,
                    )

                current_chunk += candidate

                segment = []
                segment_old_count = 0
                segment_new_count = 0
                segment_old_start = old_line
                segment_new_start = new_line

            for line in hunk_lines:

                if line.startswith("\\"):
                    segment.append(line)
                    continue

                if line.startswith("+"):
                    segment.append(line)
                    segment_new_count += 1
                    new_line += 1

                elif line.startswith("-"):
                    segment.append(line)
                    segment_old_count += 1
                    old_line += 1

                else:
                    segment.append(line)
                    segment_old_count += 1
                    segment_new_count += 1
                    old_line += 1
                    new_line += 1

                if (
                    len(prefix)
                    + len(hunk_header)
                    + len("".join(segment))
                    > max_chars
                ):
                    last_line = segment.pop()

                    if last_line.startswith("+"):
                        segment_new_count -= 1
                        new_line -= 1

                    elif last_line.startswith("-"):
                        segment_old_count -= 1
                        old_line -= 1

                    elif not last_line.startswith("\\"):
                        segment_old_count -= 1
                        segment_new_count -= 1
                        old_line -= 1
                        new_line -= 1

                    flush_segment()

                    segment_old_start = old_line
                    segment_new_start = new_line

                    segment.append(last_line)

                    if last_line.startswith("+"):
                        segment_new_count += 1
                        new_line += 1

                    elif last_line.startswith("-"):
                        segment_old_count += 1
                        old_line += 1

                    elif not last_line.startswith("\\"):
                        segment_old_count += 1
                        segment_new_count += 1
                        old_line += 1
                        new_line += 1

            flush_segment()

            # Keep original counts available for diagnostics.
            _ = old_count, new_count

    if current_chunk:
        chunks.append(current_chunk)

    print(
        f"[DIFF CHUNK] Original: {len(diff)} characters, "
        f"chunks: {len(chunks)}, "
        f"total chunk characters: "
        f"{sum(len(chunk) for chunk in chunks)}",
        flush=True,
    )

    return chunks


# ==================================================
# JSON RESPONSE PARSER
# ==================================================

def parse_json_response(raw: str) -> list:

    if not raw or not raw.strip():
        raise ValueError("AI returned an empty response")

    raw = raw.strip()

    raw = re.sub(
        r"^```(?:json)?\s*",
        "",
        raw,
        flags=re.IGNORECASE,
    )

    raw = re.sub(
        r"\s*```$",
        "",
        raw,
    ).strip()

    result = None

    try:
        result = json.loads(raw)

    except json.JSONDecodeError:

        start = raw.find("{")
        end = raw.rfind("}")

        if start != -1 and end > start:

            try:
                result = json.loads(raw[start:end + 1])

            except json.JSONDecodeError:
                result = None

        if result is None:

            start = raw.find("[")
            end = raw.rfind("]")

            if start != -1 and end > start:

                try:
                    result = json.loads(raw[start:end + 1])

                except json.JSONDecodeError:
                    result = None

    if isinstance(result, dict):
        result = result.get("findings")

    if not isinstance(result, list):

        print(
            "[JSON ERROR] Response preview:",
            repr(raw[:1000]),
            flush=True,
        )

        raise ValueError(
            "AI response must contain a findings array"
        )

    validated = []

    for item in result:

        if not isinstance(item, dict):
            continue

        file_path = item.get("file")
        message = item.get("message")

        severity = str(
            item.get("severity", "info")
        ).lower()

        if not isinstance(file_path, str):
            continue

        if not isinstance(message, str):
            continue

        if not file_path.strip() or not message.strip():
            continue

        if severity not in ("info", "warning", "error"):
            continue

        try:
            line = int(item.get("line"))

        except (ValueError, TypeError):
            continue

        if line < 1:
            continue

        validated.append({
            "file": file_path.strip(),
            "line": line,
            "severity": severity,
            "message": message.strip(),
        })

    return validated


# ==================================================
# FINDING VALIDATION
# ==================================================

def validate_findings(
    findings: list,
    changed_lines: dict,
) -> list:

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


# ==================================================
# FINDING DEDUPLICATION
# ==================================================

def merge_findings(
    existing: list,
    incoming: list,
) -> list:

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


# ==================================================
# SQL INJECTION HEURISTIC
# ==================================================

def detect_sql_injection(diff: str) -> list:
    """
    Targeted heuristic for SQL string concatenation.

    This is not a complete taint-analysis engine.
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


# ==================================================
# LANGGRAPH STATE
# ==================================================

class GraphState(TypedDict):
    diff: str
    patterns: list[str]
    findings: list[dict]


# ==================================================
# AGENT NODE FACTORY
# ==================================================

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

        diff_chunks = split_diff_into_chunks(
            diff,
            MAX_DIFF_CHARS,
        )

        if not diff_chunks:
            return {
                "findings": state.get("findings", [])
            }

        print(
            f"[{agent_name}] Starting review. "
            f"Total diff: {len(diff)} characters. "
            f"Chunks: {len(diff_chunks)}",
            flush=True,
        )

        all_findings = []

        # Supporting context is capped separately.
        # The primary chunk always remains within MAX_DIFF_CHARS.
        context_limit = min(3000, MAX_DIFF_CHARS // 3)

        for chunk_index, review_diff in enumerate(
            diff_chunks,
            start=1,
        ):

            print(
                f"[{agent_name}] Reviewing chunk "
                f"{chunk_index}/{len(diff_chunks)} "
                f"({len(review_diff)} characters)",
                flush=True,
            )

            # Gather limited context from other chunks.
            # This helps reduce false positives caused by
            # symbols appearing undefined in isolated chunks.
            context_parts = []
            context_chars = 0

            for other_index, other_chunk in enumerate(
                diff_chunks,
                start=1,
            ):

                if other_index == chunk_index:
                    continue

                if context_chars >= context_limit:
                    break

                remaining = context_limit - context_chars

                context_piece = other_chunk[:remaining]

                if context_piece:
                    context_parts.append(
                        f"\n--- Supporting context from chunk "
                        f"{other_index} ---\n"
                        f"{context_piece}"
                    )

                    context_chars += len(context_piece)

            supporting_context = "".join(context_parts)

            user_content = (
                "Review the following unified git diff.\n\n"
                "IMPORTANT RULES:\n"
                "1. Report only genuine defects on added or modified lines "
                "in the PRIMARY DIFF.\n"
                "2. Use exact new-file line numbers.\n"
                "3. Supporting context is provided only to understand "
                "relationships between code sections.\n"
                "4. Never report a finding against supporting context.\n"
                "5. Do not claim that a function, variable, class, or "
                "method is undefined or unused merely because its "
                "definition or usage is absent from the primary chunk.\n"
                "6. If evidence is insufficient, do not report the issue.\n"
                "7. Return the required JSON object only.\n\n"
                "=== PRIMARY DIFF ===\n"
                f"{review_diff}\n\n"
                "=== SUPPORTING CONTEXT ===\n"
                f"{supporting_context if supporting_context else 'None'}"
            )

            items = None

            for attempt in range(2):

                try:

                    response = client.chat.completions.create(
                        model=MODEL,
                        messages=[
                            {
                                "role": "system",
                                "content": prompt,
                            },
                            {
                                "role": "user",
                                "content": user_content,
                            },
                        ],
                        temperature=0,
                        max_tokens=1200,
                        response_format={
                            "type": "json_object"
                        },
                    )

                    raw = (
                        response.choices[0].message.content or ""
                    )

                    print(
                        f"[{agent_name}] Chunk {chunk_index}, "
                        f"attempt {attempt + 1}: "
                        f"finish_reason="
                        f"{response.choices[0].finish_reason}, "
                        f"response_length={len(raw)}, "
                        f"preview={raw[:200]!r}",
                        flush=True,
                    )

                    items = parse_json_response(raw)
                    break

                except Exception as exc:

                    print(
                        f"[{agent_name}] Chunk {chunk_index}, "
                        f"attempt {attempt + 1} failed: "
                        f"{type(exc).__name__}: {exc}",
                        flush=True,
                    )

                    if attempt == 1:
                        raise

                    print(
                        f"[{agent_name}] Retrying Ollama request...",
                        flush=True,
                    )

            for item in items:

                finding = item.copy()
                finding["agent"] = agent_name

                all_findings.append(finding)

        findings = validate_findings(
            all_findings,
            changed_lines,
        )

        if agent_name == "security":

            findings.extend(
                detect_sql_injection(diff)
            )

        findings = merge_findings(
            [],
            findings,
        )

        print(
            f"[{agent_name}] Validated findings: "
            f"{len(findings)}",
            flush=True,
        )

        return {
            "findings": merge_findings(
                state.get("findings", []),
                findings,
            )
        }

    return node



# ==================================================
# STYLE AGENT PROMPT
# ==================================================

def _style_prompt(state: GraphState) -> str:

    patterns_str = (
        "\n".join(state.get("patterns", []))
        if state.get("patterns")
        else "None"
    )

    return (
        "You are a careful software code style reviewer. "
        + COMMON_RULES
        + """
Focus on meaningful:
- Readability problems
- Naming problems
- Formatting inconsistencies
- Maintainability problems

Do not report subjective preferences as errors.
Do not report generic suggestions as defects.
SQL injection is a security issue, not a style issue.
"""
        + f"\nCommon team patterns:\n{patterns_str}"
    )


# ==================================================
# BUILD SEQUENTIAL LANGGRAPH
# ==================================================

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

    builder.add_edge(
        "static_analysis",
        "security",
    )

    builder.add_edge(
        "security",
        "style",
    )

    builder.add_edge(
        "style",
        "architecture",
    )

    builder.add_edge(
        "architecture",
        END,
    )

    builder.set_entry_point("static_analysis")

    return builder.compile()
