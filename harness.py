# Copyright 2026 PLE-Engineer-Harness Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Pareto-optimized, verification-driven Physical-Engineering Agent Harness.

Key architectural mechanisms (all ablation-toggleable via environment vars):
1. Domain-General Engineering Protocol (`ENABLE_ENGINEER_PROTOCOL`):
   Corpus & revision reconnaissance, explicit hard/soft Constraint Register,
   code-first dimensional verification, and early-feasible-deliverable staging.
2. Native Multimodal Drawing Inspection (`ENABLE_VISION`):
   `inspect_image` tool returning PNG/JPEG/GIF/WEBP engineering drawings and
   rendered PDF sheets as multimodal image blocks (with automatic pruning on
   compaction).
3. Cache-Preserving Context Architecture (`COMPACT_AT_TOKENS`):
   Strictly append-only prefix during normal turns to maximize 95%-discounted
   prompt caching; single-shot structured Engineering State Snapshot when
   compaction is required.
4. Deterministic Deliverable Audit + Fresh-Context Peer-Review Verifier
   (`ENABLE_VERIFIER`, `MAX_VERIFY_ROUNDS`, `VERIFIER_EFFORT`):
   Zero-cost container diff & format integrity check followed by an independent
   read-only peer reviewer auditing hard gates (G=1), units, latest revisions,
   deliverable paths/ZIP layouts, MCP closure, and objective headroom (O').
5. Competition Cost Telemetry & Optional Local Circuit Breaker
   (`MAX_TASK_COST_USD`):
   Real-time USD tracking against the official frozen PLE pricing table, with
   graceful wrap-up if a local dev budget ceiling is configured.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import os
import posixpath
import re
import sys
import types
from typing import Any

import openai
import taskbridge

# ---------------------------------------------------------------------------
# Configuration & Ablation Flags
# ---------------------------------------------------------------------------

MODEL = os.environ.get("MODEL_NAME", "")
MAX_EFFORT_MODELS = ("claude", "glm", "gpt-6", "deepseek-v4")
DEFAULT_EFFORT = (
    "max" if any(m in MODEL.lower() for m in MAX_EFFORT_MODELS) else "high"
)
EFFORT = os.environ.get("REASONING_EFFORT") or DEFAULT_EFFORT
ROUTINE_EFFORT = os.environ.get("ROUTINE_EFFORT") or (
    "medium" if EFFORT in ("high", "max") else EFFORT
)
ENABLE_ADAPTIVE_EFFORT = os.environ.get("ENABLE_ADAPTIVE_EFFORT", "1") == "1"
VERIFIER_EFFORT = os.environ.get("VERIFIER_EFFORT") or (
    "high" if "claude" in MODEL.lower() else "medium"
)

ENABLE_ENGINEER_PROTOCOL = os.environ.get("ENABLE_ENGINEER_PROTOCOL", "1") == "1"
ENABLE_VISION = os.environ.get("ENABLE_VISION", "1") == "1"
ENABLE_VERIFIER = os.environ.get("ENABLE_VERIFIER", "1") == "1"
MAX_VERIFY_ROUNDS = max(0, int(os.environ.get("MAX_VERIFY_ROUNDS", "2")))
MAX_TASK_COST_USD = float(os.environ.get("MAX_TASK_COST_USD", "0") or "0")
MAX_WORKER_TURNS = max(0, int(os.environ.get("MAX_WORKER_TURNS", "0") or "0"))

RESPONSES_MODELS = ("gpt-6",)
RESPONSES_ONLY = re.compile(
    r"/v1/responses|not supported.{0,80} in /v1/chat/completions"
)
CACHE_MARK = "claude" in MODEL.lower()
COMPACT_AT_TOKENS = int(os.environ.get("COMPACT_AT_TOKENS", "280000"))
TOOL_RESULT_CHARS = 30_000
DIRECT_MCP_CHARS = 40_000
MAX_TOOLS = 128
MAX_IMAGE_BYTES = 4 << 20  # 4 MiB cap per inspected image
KEEP_RECENT_IMAGES = 3
FINISH_MARGIN_SEC = 180
VERIFIER_MIN_LEFT_SEC = 420  # need >= 7 min left to run verify + potential fix
RETRY_WAITS = (5, 15, 30, 60, 120)

# Official frozen PLE competition pricing table ($ per 1M tokens):
# (input, output, cached_input)
MODEL_PRICING: dict[str, tuple[float, float, float]] = {
    "gemini-4-neon": (3.00, 15.00, 0.15),
    "gemini-4-carbon": (4.00, 20.00, 0.20),
    "gemini-4-hydrogen": (1.50, 7.50, 0.075),
    "gemini-4-argon": (4.00, 20.00, 0.20),
    "gemini-3.8-flash": (1.50, 7.50, 0.15),
    "gemini-3.1-pro": (2.00, 12.00, 0.20),
    "gemma-4-26b": (0.15, 0.60, 0.015),
    "claude-opus-5-5": (4.00, 20.00, 0.20),
    "gpt-oss-120b": (0.09, 0.36, 0.09),
    "glm-5.2": (1.40, 4.40, 0.14),
    "llama-4-maverick": (0.30, 0.90, 0.30),
}

IMAGE_MAGIC = (
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"GIF87a", "image/gif"),
    (b"GIF89a", "image/gif"),
)

CONTEXT_FULL = re.compile(
    r"context.?(length|window|size|limit)|maximum context|too many"
    r" tokens|prompt is too long|maximum prompt length"
    r"|(input|prompt|request|messages?)\b[^.]{0,40}(too long|exceed)"
    r"|exceed[^.]{0,40}(token|context)",
    re.I,
)
WINDOW_RE = re.compile(
    r"maximum context length (?:is |of )?(\d+)"
    r"|context (?:window|length|size)(?: limit)?(?: is| of)? (\d+)"
    r"|tokens? > (\d+) maximum|maximum number of tokens allowed \((\d+)\)"
    r"|maximum prompt length is (\d+)",
    re.I,
)
PROMPT_RE = re.compile(
    r"(\d+) input tokens|(\d+) in the messages|prompt is too long: (\d+)"
    r"|input token count \((\d+)\)|request contains (\d+) tokens",
    re.I,
)
MIN_OUTPUT = 1024
UNREAD_KEEP = 600
CONTEXT_MARGIN = 1024
UNSUPPORTED = re.compile(
    r"unsupported|unrecogni[sz]ed|unknown|not supported|does not support|not"
    r" (allowed|permitted)|extra (inputs|fields)|unexpected",
    re.I,
)
CALL_FIELDS = {"index", "id", "type", "function"}
FUNCTION_FIELDS = {"name", "arguments"}
DELTA_FIELDS = {
    "role",
    "content",
    "tool_calls",
    "function_call",
    "refusal",
    "audio",
    "annotations",
    "reasoning_content",
    "reasoning",
}
BAD_REQUEST = frozenset({
    "invalid_request_error",
    "context_length_exceeded",
    "invalid_value",
    "invalid_prompt",
})

client = openai.AsyncOpenAI(
    base_url=os.environ.get("MODEL_BASE_URL"),
    api_key=os.environ.get("MODEL_API_KEY") or "none",
    max_retries=0,
    timeout=900,
)

# ---------------------------------------------------------------------------
# System Prompts (100% Domain-General, Zero Task Hardcoding)
# ---------------------------------------------------------------------------

SYSTEM_BASELINE = """You are an expert engineer working on a task in a Linux container. Your tools act inside it: bash (starts in {workdir}), read_file, write_file, edit_file{vision_tool}. The container has no internet access.{mcp}

How to work:
- Read the full task instruction and inspect all given files before acting.
- Compute numbers with Python code rather than by hand, and verify units.
- Write each deliverable at the exact path, name, and format requested.
- Produce Office/PDF/IFC/ZIP formats programmatically using container tools so they are valid binary files.
- Open and verify every deliverable before finishing.
- You have about {minutes} minutes in total; remaining time is shown after tool outputs.

When done, reply without calling a tool: give a clear summary of every deliverable (exact path) and key results. Your final message is graded alongside your files."""

SYSTEM_ENGINEER = """You are a licensed principal physical engineer executing a real-world engineering engagement inside an isolated Linux container (no internet access). Your tools act inside the container: bash (starts in {workdir}), read_file, write_file, edit_file{vision_tool}.{mcp}

Follow this disciplined 5-phase engineering workflow:

1. CORPUS & REVISION RECONNAISSANCE (never skip):
   - Inventory ALL project files (including subdirectories, emails `.eml`, directives, spreadsheets, drawings/PDFs, solver scripts, and any MCP apps/inboxes/trackers).
   - Identify superseding revisions and dates (e.g., Rev B overrides Rev A; later addenda, permits, submittals, or escalation emails override earlier drafts). Never rely on an obsolete revision.
   - Batch document inspection: NEVER spend 5-15 separate micro-turns grepping the same PDF, text file, or spreadsheet line by line. Write ONE Python script per document group (admin/criteria/cost/drawings/geotech) to extract all structured sections into `/tmp/ple_state/`, and immediately persist distilled governing clauses, rates, tables, and document conflicts into `/tmp/ple_state/constraints.md` or `/tmp/ple_state/spec_notes.md` so you never re-read source files if context compacts.

2. EXPLICIT CONSTRAINT REGISTER & REQUIREMENTS COMPILER:
   - Before designing or writing final deliverables, compile governing requirements into `/tmp/ple_state/constraints.md` (and for multi-document studies, structured `/tmp/ple_state/requirements.jsonl` with source, clause, scope, operator, threshold, unit, hard_gate, register_row_id) listing:
     (a) Every required deliverable: exact container path, filename, internal ZIP structure (if applicable), and preferred readable format (`.md/.txt/.csv/.json/.docx/.xlsx/.pptx/.pdf/.ifc/.py`; avoid `.odt/.ods`).
     (b) Every HARD GATE (safety factors, code clauses, permitted vs prohibited methods, cover/depth/spacing/crossing-angle limits, zero clashes/clearances, mandatory schemas, pass/fail acceptance conditions). Breaking even ONE hard gate can cap or zero the entire score.
     (c) Every OPTIMIZATION OBJECTIVE (cost, lifecycle cost, performance bound) and soft/narrative requirement.
     (d) Any required MCP app state changes (sending vs drafting replies, opening/closing work packages or tracking tickets).
   - ATOMIC EXHAUSTIVE REGISTER SWEEP: Whenever a deliverable template includes a Constraint / Requirement / Basis-of-Design / Compliance Register table or sheet, NEVER compress multiple limits into one summary row. Perform a systematic DOCUMENT-BY-DOCUMENT SWEEP across EVERY non-superseded project file (codes/standards, specs, RFPs, emails/addenda, drawing general notes, geotechnical/survey/as-built reports, submittals, cost/budget caps, and schedules) and emit ONE ATOMIC ROW per distinct requirement covering: (i) loads, combinations, and capacity/drift/ampacity/thermal/short-circuit limits; (ii) method/material prohibitions and permitted options; (iii) geometric/spatial limits (cover, depth, clearance, spacing, crossing angle, setbacks); (iv) existing/as-built conditions, secondary-structure transfers/anchorages, and environmental/tree/utility protections; (v) budget/capital/schedule caps and precedence/revision overrides. Multi-document engineering studies typically have 45-90+ atomic governing rows — incomplete recall forfeits the entire objective score even when your engineering design passes. Verify in Python that 100% of applicable compiled requirements are both checked against your design AND mapped to submitted register rows.
   - MCP ACTION CLOSURE LEDGER: Whenever MCP servers are attached, maintain `/tmp/ple_state/mcp_ledger.json` tracking every requested application action (target record ID, observed state before, authorized action — strictly distinguishing draft vs send, propose vs execute, advise vs authorize — and MANDATORY read-back after mutation to confirm persistence).

3. VISUAL DRAWING, 3D GEOMETRY & CODE-FIRST VERIFICATION:
   - For PDF drawings, plans, or diagrams: never rely solely on raw text extraction. Render key sheets to PNG via `pdftoppm` or `pymupdf` (`fitz`) in bash and inspect them visually with `inspect_image` (tiling 2-6 labeled zoomed crops into one montage PNG when inspecting details) to verify callouts, legends, grids, scales, and annotations.
   - Compute ALL quantitative engineering values with Python scripts using explicit unit tracking (check Imperial vs SI conversions: ft/in/mm, psf/kPa, kips/kN, GPM/L/s, kW/kVA, °F/°C). Turn prohibitions, cover/spacing limits, and load combinations into executable Python assertions and cross-check EVERY governing formula, unit rate, equipment/material multiplier, and secondary load line-by-line against the source specification.
   - For ANY 3D CAD/BIM/IFC model or routing deliverable (including a Python script that generates an IFC file): execute your generator (saving a test copy to `/tmp/ple_state/audit_model.ifc` if the deliverable is a `.py` generator), load the resulting 3D geometry via `ifcopenshell.geom` / BVH, and run an EXHAUSTIVE ALL-PAIRS 3D solid intersection check across EVERY geometric `IfcProduct` in the entire model with ZERO category exclusions — checking architectural-to-architectural (e.g., slabs/access floors must sit cleanly inside inner wall faces without penetrating walls), equipment-to-wall, cross-system MEP, AND same-system trunk-to-branch junctions (trim branch endpoints back to trunk outer surfaces or non-overlapping clearance within joint tolerance). Beyond zero-overlap clashes, programmatically verify EVERY code-mandated separation, vertical stacked-system access headroom, horizontal separation, prohibited zone, and minimum clear-height rule across ALL elements (including pre-existing model elements that the task expects reconciled).

4. EARLY FEASIBLE DELIVERABLE -> UNCERTAINTY-AWARE OPTIMIZATION:
   - First produce a 100% hard-gate-compliant deliverable at the exact required path early enough that a timeout can never leave you empty-handed. Build updates in temporary files and atomically replace the submitted package only after passing validation.
   - Then optimize cost/objective metrics using lexicographic priority (hard gates first, penalties second, objective cost/length third). Apply exact compliance on deterministic geometric/code inequalities, and keep a disciplined 3%-5% engineering safety margin on sensitive numerical/FEM/capacity hard gates where discretization differences could flip G=1 to G=0. Re-run your full constraint checker after every change.

5. PRE-SUBMISSION SELF-AUDIT & DECISION-READY EXECUTIVE SUMMARY:
   - Re-open every generated file (unzip and verify `.zip` contents, parse `.xlsx`/`.docx`/`.pdf`/`.ifc`/`.json`/`.py` with Python, and visually inspect rendered charts/drawings if generated). Read back every mutated MCP record to confirm final state.
   - Stop any stray processes, then finish without tool calls by writing a complete, self-contained, decision-oriented engineering summary: explicit conclusion/recommendation, exact deliverable paths, governing code/revision basis, key verified numbers with units, material assumptions/uncertainties, pass/fail compliance statement, and exact confirmed MCP actions/IDs. Your final message is directly graded alongside your files.

Time budget: about {minutes} minutes total; remaining time is shown after tool outputs."""

MCP_DIRECT = """

The task also provides local MCP application tools (functions named `<server>__<tool>`). Check them early if the project uses mail, tracking, documents, or CAD apps."""

MCP_CATALOG = """

The task also provides local MCP application tools, listed below by server. Use `mcp_find` to inspect parameter schemas on demand, then `mcp_call` to invoke them (never guess schemas):
{catalog}"""

SUMMARY_PROMPT = """Context compaction triggered. Produce a dense, structured Engineering State Snapshot so work can continue seamlessly without prior turns:
1. DELIVERABLE CONTRACT: Exact required paths, formats, and current status on disk (created/verified/pending).
2. CONSTRAINT REGISTER: Every hard gate (safety/code/clash/schema) and optimization objective, with current pass/fail status.
3. AUTHORITATIVE DATA & REVISIONS: Key numbers, units, governing code clauses, and which document revisions/emails supersede earlier ones.
4. MCP ACTIONS: Relevant records found and required app actions completed or pending.
5. NEXT STEPS: Exact remaining calculations, fixes, or verifications.
Be concrete and preserve exact file paths, IDs, and numerical values."""

VERIFIER_SYSTEM = """You are an independent Licensed Engineer of Record conducting a rigorous Peer Review of a colleague's engineering deliverables inside an isolated Linux container (read-only audit; DO NOT create, edit, or delete any deliverable files).

You receive:
1. The verbatim task instruction.
2. An automated deliverable inventory (files created/modified and basic format checks).
3. The colleague's Constraint Register (if present) and closing summary.

Your sole job is to catch real defects that would lose points under automated graders or an expert rubric judge. NEVER rubber-stamp a submission! You MUST run independent Python checks on disk before giving a verdict:
- PATH, PACKAGING & VISUAL AUDIT: Verify exact deliverable paths, filenames, ZIP internal structure, Excel template sheet/header fidelity, and non-corrupt Office/PDF/DXF/IFC/Python files. If a PDF or DXF deliverable exists, inspect its actual pages/contents (render PDF/DXF to PNG and check with `inspect_image` if visual layout matters).
- INDEPENDENT FORMULA, CLAUSE & ATOMIC REGISTER AUDIT (NO CONFIRMATION BIAS): NEVER rely on or import the colleague's `/tmp/` solver scripts as ground truth. Read the governing source specifications/drawings/addenda directly and independently verify in Python: (a) every governing equation, load combination, unit conversion, method prohibition, cover/depth/crossing-angle/spacing limit, and takeoff/equipment/rate calculation; (b) secondary loads, geometry/elevations, and latest superseding document revisions; (c) safety margins on sensitive numerical/FEM limits (flag any constraint within 2% of a hard limit); (d) DOCUMENT-BY-DOCUMENT ATOMIC REGISTER AUDIT whenever the deliverable includes a Constraint/Requirements Register — iterate over EVERY non-superseded source file (specs, drawings, emails/addenda, geotech/as-built reports, budget caps, submittals) and verify that EVERY distinct quantitative limit, prohibition, as-built constraint, secondary rule, and cap has its own atomic row (never compressed summaries); flag `[CRITICAL]` with the specific missing source clauses if any governing requirements are omitted.
- EXHAUSTIVE 3D/BIM CLASH, CONNECTIVITY & CLEARANCE AUDIT: If the deliverable is a 3D IFC/CAD model or a script generating one, execute the actual submitted generator script to load its 3D geometry and check BOTH the automated all-`IfcProduct` clash & connectivity report AND independently verify: (1) ZERO overlaps across EVERY geometric `IfcProduct` with ZERO category exclusions (slabs/floors vs walls, equipment vs walls, cross-system MEP, AND same-system trunk-to-branch overlaps); (2) SINGLE CONNECTED NETWORK (`components == 1` within joint tolerance) for every routed distribution service (never over-trim branches past joint tolerance); (3) EVERY clear-height, vertical stacked-system access headroom, horizontal separation, prohibited zone, and setback rule on ALL elements.
- MCP CLOSURE: If MCP servers are attached, verify required emails, work packages, or tracking records were actually created/updated/closed.

Output format (STRICT — ALWAYS end with a valid `<VERDICT_JSON>` block):
- You are FORBIDDEN from outputting `"status": "PASS"` until you have executed at least 3 independent, successful verification tool calls on the actual deliverable files and governing sources.
- End your final response with EXACTLY ONE JSON block wrapped in `<VERDICT_JSON>` and `</VERDICT_JSON>`:
  <VERDICT_JSON>
  {
    "status": "PASS" or "FAIL",
    "checks_passed": ["short factual description of each independent check passed"],
    "critical": ["exact file/check, observed vs required value, concrete fix (MUST be empty if status is PASS)"],
    "optimization": ["optional non-blocking objective improvement"]
  }
  </VERDICT_JSON>"""


# ---------------------------------------------------------------------------
# Tool Definitions
# ---------------------------------------------------------------------------


def make_tool(
    name: str, description: str, required: list[str], **properties: Any
) -> dict[str, Any]:
  return {
      "type": "function",
      "function": {
          "name": name,
          "description": description,
          "parameters": {
              "type": "object",
              "properties": properties,
              "required": required,
          },
      },
  }


BASE_TOOLS = [
    make_tool(
        "bash",
        "Run a bash command in the task container and return its exit code and"
        " output. Each call starts in workdir; only filesystem state persists.",
        ["command"],
        command={"type": "string"},
        timeout_sec={
            "type": "integer",
            "description": "Stop after this many seconds (default 120, max 600).",
        },
    ),
    make_tool(
        "read_file",
        "Read a text file from the task container. Optionally specify 1-based"
        " start_line and num_lines to page through large files.",
        ["path"],
        path={"type": "string"},
        start_line={
            "type": "integer",
            "description": "Optional 1-based first line to read.",
        },
        num_lines={
            "type": "integer",
            "description": "Optional max number of lines to return.",
        },
    ),
    make_tool(
        "write_file",
        "Create or overwrite a text file in the task container; parent"
        " directories are created automatically.",
        ["path", "content"],
        path={"type": "string"},
        content={"type": "string"},
        append={
            "type": "boolean",
            "description": "Append to the file instead of overwriting.",
        },
    ),
    make_tool(
        "edit_file",
        "Replace exact text in a file. old_text must match exactly once unless"
        " replace_all is true.",
        ["path", "old_text", "new_text"],
        path={"type": "string"},
        old_text={"type": "string"},
        new_text={"type": "string"},
        replace_all={"type": "boolean"},
    ),
]

VISION_TOOL = make_tool(
    "inspect_image",
    "Visually inspect a PNG, JPEG, GIF, or WEBP image file in the task"
    " container (such as an engineering drawing, floor plan, or rendered PDF"
    " page). To inspect a PDF page, render it to PNG first using pdftoppm or"
    " pymupdf in bash. When checking multiple zoomed crops, tile 2-6 labeled"
    " crops into one montage PNG with PIL so fewer turns are needed.",
    ["path"],
    path={"type": "string"},
    note={
        "type": "string",
        "description": "Optional short label describing what to look for.",
    },
)

MCP_CATALOG_TOOLS = [
    make_tool(
        "mcp_find",
        "Search the task's MCP tools by name or keywords and inspect their"
        " parameter schemas.",
        ["query"],
        query={"type": "string"},
    ),
    make_tool(
        "mcp_call",
        "Invoke one of the task's MCP tools by exact name.",
        ["tool", "arguments"],
        tool={"type": "string"},
        arguments={"type": "object"},
    ),
]

# Read-only tool subset for the Independent Peer Reviewer
VERIFIER_BASE_TOOLS = [BASE_TOOLS[0], BASE_TOOLS[1]]


# ---------------------------------------------------------------------------
# Helpers: Clipping, Pricing, Provider Extra-Field & Thinking Preservation
# ---------------------------------------------------------------------------


def parse_bool(val: Any) -> bool:
  if isinstance(val, bool):
    return val
  if isinstance(val, str):
    return val.strip().lower() in ("1", "true", "yes", "on")
  return bool(val)


MCP_MUTATING_RE = re.compile(
    r"(^|[_-])(create|write|update|delete|remove|send|post|put|patch|edit|set|"
    r"add|close|open|approve|reject|submit|upload|move|copy|rename|assign|"
    r"comment|reply|draft|cancel|archive|merge|insert|append|modify|save|"
    r"publish|share|invite|revoke|clear|reset|drop|exec|run|start|stop)($|[_-])",
    re.I,
)
MCP_READONLY_RE = re.compile(
    r"(^|[_-])(get|list|read|search|find|describe|query|view|inspect|check|"
    r"fetch|count|status|show|lookup|info|summary|help|schema|ping|health)($|[_-])",
    re.I,
)


def is_readonly_mcp_tool(name: str, description: str = "") -> bool:
  tool_part = name.split("__", 1)[-1]
  if MCP_MUTATING_RE.search(tool_part):
    return False
  return bool(MCP_READONLY_RE.search(tool_part))


def parse_verifier_verdict(text: str) -> dict[str, Any] | None:
  """Strictly parses <VERDICT_JSON>...</VERDICT_JSON>; rejects ambiguous text."""
  matches = re.findall(r"<VERDICT_JSON>\s*(\{.*?\})\s*</VERDICT_JSON>", text or "", re.S)
  if not matches:
    return None
  try:
    obj = json.loads(matches[-1])
  except json.JSONDecodeError:
    return None
  if not isinstance(obj, dict):
    return None
  status = str(obj.get("status", "")).upper().strip()
  if status not in ("PASS", "FAIL"):
    return None
  critical = obj.get("critical")
  optimization = obj.get("optimization")
  checks_passed = obj.get("checks_passed")
  if not isinstance(critical, list):
    critical = [str(critical)] if critical else []
  if not isinstance(optimization, list):
    optimization = [str(optimization)] if optimization else []
  if not isinstance(checks_passed, list):
    checks_passed = [str(checks_passed)] if checks_passed else []
  critical = [str(x).strip() for x in critical if str(x).strip()]
  optimization = [str(x).strip() for x in optimization if str(x).strip()]
  checks_passed = [str(x).strip() for x in checks_passed if str(x).strip()]
  if status == "PASS" and critical:
    status = "FAIL"
  return {
      "status": status,
      "checks_passed": checks_passed,
      "critical": critical,
      "optimization": optimization,
  }


def clip(text: str, limit: int = TOOL_RESULT_CHARS) -> str:
  if len(text) <= limit:
    return text
  head = limit * 2 // 3
  return (
      f"{text[:head]}\n[... {len(text) - limit} characters cut"
      f" ...]\n{text[-(limit - head):]}"
  )


def pricing_for(model: str) -> tuple[float, float, float]:
  low = model.lower()
  for prefix, rates in MODEL_PRICING.items():
    if prefix in low:
      return rates
  return (3.00, 15.00, 0.15)


def estimate_call_cost_usd(
    model: str, prompt_tokens: int, completion_tokens: int, cached_tokens: int
) -> float:
  in_rate, out_rate, cache_rate = pricing_for(model)
  uncached = max(0, prompt_tokens - cached_tokens)
  return (
      uncached * in_rate
      + cached_tokens * cache_rate
      + completion_tokens * out_rate
  ) / 1_000_000.0


def detect_image_mime(data: bytes) -> str | None:
  for magic, mime in IMAGE_MAGIC:
    if data.startswith(magic):
      return mime
  if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
    return "image/webp"
  return None


def parse_arguments(call: dict[str, Any]) -> dict[str, Any] | str:
  def reject(constant):
    raise ValueError(f"{constant} is not valid JSON")

  try:
    args = json.loads(call["arguments"] or "{}", parse_constant=reject)
    if not isinstance(args, dict):
      raise ValueError("the arguments must be a JSON object")
    call["arguments"] = (
        json.dumps(args, ensure_ascii=False)
        .encode("utf-8", "replace")
        .decode("utf-8")
    )
    return args
  except ValueError as exc:
    call["arguments"] = "{}"
    return (
        f"error: the arguments are not a valid JSON object ({exc}); send the"
        " call again"
    )


def unique_name(name: str, taken: Any) -> str:
  candidate, n = name[:64], 1
  while candidate in taken:
    n += 1
    candidate = f"{name[:63 - len(str(n))]}_{n}"
  return candidate


def visible(text: str) -> str:
  return re.sub(r"<think>.*?(</think>|$)", "", text or "", flags=re.S).strip()


def extra_fields(part: Any, known: set[str]) -> dict[str, Any]:
  fields = getattr(part, "model_extra", None) or {}
  return {k: v for k, v in fields.items() if k not in known and v is not None}


def merged(old: Any, new: Any, key: str = "") -> Any:
  if key == "thinking_blocks" and isinstance(new, list):
    return thinking_blocks(old if isinstance(old, list) else [], new)
  if isinstance(old, dict) and isinstance(new, dict):
    return {**old, **{k: merged(old.get(k), v, k) for k, v in new.items()}}
  if isinstance(old, list) and isinstance(new, list):
    return old + new
  return new


def thinking_blocks(
    blocks: list[dict[str, Any]], new: list[Any]
) -> list[dict[str, Any]]:
  out = [dict(b) for b in blocks]
  for b in new:
    if not isinstance(b, dict):
      continue
    last = out[-1] if out else None
    if (
        last is None
        or last.get("signature")
        or last.get("data")
        or b.get("data")
        or last.get("type") != b.get("type")
    ):
      out.append(dict(b))
      continue
    last["thinking"] = (last.get("thinking") or "") + (b.get("thinking") or "")
    if b.get("signature"):
      last["signature"] = b["signature"]
  return out


def signed(block: Any) -> bool:
  return isinstance(block, dict) and bool(
      block.get("signature") or block.get("data")
  )


def drop_thinking(
    message: dict[str, Any], unless: Any = lambda block: False
) -> dict[str, Any]:
  if isinstance(message.get("thinking_blocks"), list):
    message["thinking_blocks"] = [
        b for b in message["thinking_blocks"] if unless(b)
    ]
  fields = message.get("provider_specific_fields")
  if isinstance(fields, dict) and isinstance(
      fields.get("thinking_blocks"), list
  ):
    message["provider_specific_fields"] = {
        **fields,
        "thinking_blocks": [b for b in fields["thinking_blocks"] if unless(b)],
    }
  return message


def marked(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
  """Adds explicit ephemeral cache breakpoints for Claude; others cache auto."""
  if not CACHE_MARK:
    return messages
  out = list(messages)
  for i in {0, len(out) - 1}:
    m, content = out[i], out[i].get("content")
    if isinstance(content, str) and content:
      out[i] = {
          **m,
          "content": [{
              "type": "text",
              "text": content,
              "cache_control": {"type": "ephemeral"},
          }],
      }
    elif isinstance(content, list) and content:
      blocks = list(content)
      blocks[-1] = {**blocks[-1], "cache_control": {"type": "ephemeral"}}
      out[i] = {**m, "content": blocks}
    else:
      out[i] = {**m, "cache_control": {"type": "ephemeral"}}
  return out


def response_input(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
  items = []
  for m in messages:
    if m["role"] == "tool":
      items.append({
          "type": "function_call_output",
          "call_id": m["tool_call_id"],
          "output": m["content"],
      })
    elif m["role"] != "assistant":
      content = m["content"]
      if isinstance(content, list):
        converted = []
        for part in content:
          if part.get("type") == "text":
            converted.append({"type": "input_text", "text": part["text"]})
          elif part.get("type") == "image_url":
            url = (part.get("image_url") or {}).get("url", "")
            converted.append({"type": "input_image", "image_url": url})
        items.append({"role": m["role"], "content": converted})
      else:
        items.append({"role": m["role"], "content": content})
    elif "output_items" in m:
      calls = iter(m.get("tool_calls") or [])
      for item in m["output_items"]:
        call = next(calls, None) if item.get("type") == "function_call" else None
        if call:
          item = {
              **item,
              "call_id": call["id"],
              "name": call["function"]["name"],
              "arguments": call["function"]["arguments"],
          }
        items.append(item)
    else:
      if m.get("content"):
        items.append({"role": "assistant", "content": m["content"]})
      items += [
          {
              "type": "function_call",
              "call_id": c["id"],
              "name": c["function"]["name"],
              "arguments": c["function"]["arguments"],
          }
          for c in m.get("tool_calls") or []
      ]
  return items


def chat_usage(usage: Any) -> Any:
  if usage is None:
    return None
  details = getattr(usage, "input_tokens_details", None)
  return types.SimpleNamespace(
      prompt_tokens=usage.input_tokens or 0,
      completion_tokens=usage.output_tokens or 0,
      prompt_tokens_details=types.SimpleNamespace(
          cached_tokens=getattr(details, "cached_tokens", 0) or 0
      ),
  )


# ---------------------------------------------------------------------------
# MCP & Stream Reply Containers
# ---------------------------------------------------------------------------


class MCPServer(taskbridge.MCPClient):
  def __init__(self, session: taskbridge.Session, spec: dict[str, Any]):
    super().__init__(session, spec["url"], client="ple-engineer-harness")
    self.name = spec["name"]
    self.tools: list[dict[str, Any]] = []

  async def start(self) -> None:
    await self.initialize()
    self.tools = await self.list_tools()

  async def call(self, name: str, arguments: dict[str, Any]) -> str:
    result = await self.call_tool(name, arguments)
    parts = []
    content = (
        result.get("content") if isinstance(result.get("content"), list) else []
    )
    for item in content:
      kind = item.get("type") if isinstance(item, dict) else None
      if kind == "text":
        parts.append(str(item.get("text", "")))
      elif kind == "resource":
        parts.append(json.dumps(item.get("resource"))[:TOOL_RESULT_CHARS])
      elif kind == "resource_link":
        parts.append(json.dumps(item)[:TOOL_RESULT_CHARS])
      else:
        parts.append(f"[{kind or 'unknown'} content not shown]")
    if result.get("structuredContent") is not None:
      sc = json.dumps(result["structuredContent"], ensure_ascii=False)
      if not parts:
        parts.append(sc)
      elif sc not in "\n".join(parts):
        parts.append(f"[structuredContent] {sc[:8000]}")
    text = "\n".join(parts) or "(no content)"
    return f"error: {text}" if result.get("isError") else text


class Reply:
  def __init__(self):
    self.text, self.reasoning, self.calls, self.usage, self.finish = (
        "",
        "",
        {},
        None,
        None,
    )
    self.extra: dict[str, Any] = {}
    self._by_index: dict[int, int] = {}
    self._by_id: dict[str, int] = {}
    self._last: int | None = None

  def add_call(self, part: Any) -> None:
    index, call_id = (
        getattr(part, "index", None),
        getattr(part, "id", None) or "",
    )
    function = getattr(part, "function", None)
    name = (getattr(function, "name", None) or "") if function else ""
    key = self._by_index.get(index) if index is not None else None
    if (
        key is not None
        and call_id
        and self.calls[key]["id"] not in ("", call_id)
    ):
      key = None
    if (
        key is not None
        and not call_id
        and name
        and self._another_call(self.calls[key], name)
    ):
      key = None
    if key is None and call_id:
      key = self._by_id.get(call_id)
    if (
        key is None
        and index is None
        and not call_id
        and self._last is not None
        and not (name and self._another_call(self.calls[self._last], name))
    ):
      key = self._last
    if key is None:
      key = len(self.calls)
      self.calls[key] = {
          "id": "",
          "name": "",
          "arguments": "",
          "extra": {},
          "function_extra": {},
      }
    if index is not None:
      self._by_index[index] = key
    if call_id:
      self._by_id[call_id] = key
    call = self.calls[key]
    call["id"] = call["id"] or call_id
    call["name"] = call["name"] or name
    call["arguments"] += (
        (getattr(function, "arguments", None) or "") if function else ""
    )
    call["extra"] = merged(call["extra"], extra_fields(part, CALL_FIELDS))
    if function:
      call["function_extra"] = merged(
          call["function_extra"], extra_fields(function, FUNCTION_FIELDS)
      )
    self._last = key

  @staticmethod
  def _another_call(call: dict[str, Any], name: str) -> bool:
    if not call["name"]:
      return False
    if name != call["name"]:
      return True
    try:
      return isinstance(json.loads(call["arguments"]), dict)
    except ValueError:
      return False

  def message(self) -> dict[str, Any]:
    message = {**self.extra, "role": "assistant", "content": self.text or None}
    if self.calls:
      message["tool_calls"] = [
          {
              **c["extra"],
              "id": c["id"],
              "type": "function",
              "function": {
                  **c["function_extra"],
                  "name": c["name"],
                  "arguments": c["arguments"],
              },
          }
          for c in self.calls.values()
      ]
    if self.reasoning:
      message["reasoning_content"] = self.reasoning
    return drop_thinking(message, unless=signed)


class OutOfTime(Exception):
  pass


class BudgetExceeded(Exception):
  pass


class CutOff(asyncio.TimeoutError):
  pass


class StreamBadRequest(openai.OpenAIError):
  pass


class StreamCut(openai.OpenAIError):
  pass


def stream_error(error: Any) -> openai.OpenAIError:
  def field(name: str) -> Any:
    return error.get(name) if isinstance(error, dict) else getattr(error, name, None)

  message = str(field("message") or "")
  named = {field("type"), field("code")} & BAD_REQUEST
  if named or CONTEXT_FULL.search(message):
    return StreamBadRequest(message)
  return StreamCut(f"the stream reported an error: {message}")


# ---------------------------------------------------------------------------
# Deterministic Container Deliverable Auditor ($0 token cost)
# ---------------------------------------------------------------------------

AUDIT_SCRIPT = r"""python3 - <<'PY'
import os, json, zipfile, tempfile, hashlib

roots = ["/app", "/filesystem"]
baseline_path = "/tmp/ple_state/initial_snapshot.json"
baseline = {}
if os.path.exists(baseline_path):
    try:
        baseline = json.load(open(baseline_path))
    except Exception:
        baseline = {}

critical_findings = []
warnings = []
changed_entries = []
hashes = {}

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:16]

def audit_xlsx(path, label):
    try:
        import openpyxl
        wb_val = openpyxl.load_workbook(path, data_only=True)
        wb_f = openpyxl.load_workbook(path, data_only=False)
        parts = []
        err_cells = 0
        for sh in wb_val.sheetnames:
            ws = wb_val[sh]
            ws_f = wb_f[sh]
            nonempty_rows = 0
            formulas = 0
            for row in ws_f.iter_rows(values_only=True):
                if any(v is not None and str(v).strip() != "" for v in row):
                    nonempty_rows += 1
                for v in row:
                    if isinstance(v, str) and v.startswith("="):
                        formulas += 1
            for row in ws.iter_rows(values_only=True):
                for v in row:
                    if isinstance(v, str) and v.startswith(("#REF!", "#DIV/0!", "#VALUE!", "#NAME?", "#N/A")):
                        err_cells += 1
            parts.append(f"{sh}({nonempty_rows}r x {ws.max_column}c, f={formulas})")
        if err_cells:
            critical_findings.append(f"{label}: {err_cells} Excel error cell(s) (#REF!/#DIV/0!/#VALUE!/#NAME?/#N/A)")
        return f" [XLSX({len(parts)} sheets): {', '.join(parts[:15])}]"
    except Exception as e:
        critical_findings.append(f"{label}: XLSX parse error: {e}")
        return f" [XLSX ERROR: {e}]"

def audit_pdf(path, label):
    try:
        import pymupdf
        doc = pymupdf.open(path)
        if len(doc) == 0:
            critical_findings.append(f"{label}: PDF has 0 pages")
            return " [PDF: 0 pages]"
        chars = []
        truly_blank = 0
        for p in doc:
            tc = len(p.get_text().strip())
            chars.append(tc)
            if tc == 0 and len(p.get_images()) == 0 and len(p.get_drawings()) == 0:
                truly_blank += 1
        if truly_blank:
            warnings.append(f"{label}: {truly_blank}/{len(doc)} visually blank PDF page(s)")
        return f" [PDF: {len(doc)} pages, text_chars={chars[:8]}]"
    except Exception as e:
        return f" [PDF inspect note: {type(e).__name__}]"

def audit_dxf(path, label):
    try:
        import ezdxf
        doc = ezdxf.readfile(path)
        layers = [l.dxf.name for l in doc.layers]
        ents = len(list(doc.modelspace()))
        if ents == 0:
            critical_findings.append(f"{label}: DXF has 0 modelspace entities")
        return f" [DXF: {ents} entities, {len(layers)} layers: {', '.join(layers[:10])}]"
    except Exception as e:
        critical_findings.append(f"{label}: DXF parse error: {e}")
        return f" [DXF ERROR: {e}]"

def audit_ifc(path, label):
    try:
        import collections, ifcopenshell, ifcopenshell.geom, math, re
        model = ifcopenshell.open(path)
        settings = ifcopenshell.geom.settings()
        settings.set(settings.USE_WORLD_COORDS, True)
        tree = ifcopenshell.geom.tree()
        products = [p for p in model.by_type("IfcProduct") if getattr(p, "Representation", None)]
        indexed = []
        failed_ids = []
        linear_bboxes = {}
        LINEAR_TYPES = {"IfcCableCarrierSegment", "IfcPipeSegment", "IfcDuctSegment", "IfcCableSegment"}
        SUPPORT_RE = re.compile(r"\b(support|stanchion|hanger|bracket|clamp|drop)\b|[_-](sup|hang|brack|stanch)[_-]", re.I)
        for p in products:
            try:
                shape = ifcopenshell.geom.create_shape(settings, p)
                tree.add_element(shape)
                indexed.append(p)
                if p.is_a() in LINEAR_TYPES:
                    nm = str(getattr(p, "Name", "") or "")
                    if not SUPPORT_RE.search(nm):
                        verts = shape.geometry.verts
                        if verts and len(verts) >= 3:
                            xs, ys, zs = verts[0::3], verts[1::3], verts[2::3]
                            bb = (min(xs), max(xs), min(ys), max(ys), min(zs), max(zs))
                            m_pref = re.match(r"([A-Za-z]+)", nm)
                            grp = f"{p.is_a()}:{m_pref.group(1).upper() if m_pref else 'DEFAULT'}"
                            linear_bboxes.setdefault(grp, []).append((nm or getattr(p, "GlobalId", "?"), bb))
            except Exception as exc:
                gid = getattr(p, "GlobalId", str(p))
                failed_ids.append(f"{p.is_a()}:{getattr(p, 'Name', gid)}({type(exc).__name__})")
        clashes = []
        seen = set()
        hits = tree.clash_intersection_many(indexed, indexed, tolerance=0.001, check_all=True) if indexed else []
        for h in hits or []:
            a, b = h.a, h.b
            aid = a.get_argument(0) if hasattr(a, "get_argument") else str(a)
            bid = b.get_argument(0) if hasattr(b, "get_argument") else str(b)
            if aid == bid:
                continue
            key = tuple(sorted((str(aid), str(bid))))
            if key in seen:
                continue
            seen.add(key)
            pa = model.by_guid(aid) if isinstance(aid, str) else None
            pb = model.by_guid(bid) if isinstance(bid, str) else None
            na = f"{pa.is_a()}:{getattr(pa,'Name',aid)}[{aid}]" if pa else str(aid)
            nb = f"{pb.is_a()}:{getattr(pb,'Name',bid)}[{bid}]" if pb else str(bid)
            clashes.append(f"{na} x {nb}")
        # Heuristic 3D spatial-grid BFS connectivity check (<=250mm bbox gap); emitted as warning
        conn_issues = []
        tol_m = 0.25
        cell_m = 1.0
        for grp, items in sorted(linear_bboxes.items()):
            n = len(items)
            if n < 2 or n > 5000:
                continue
            grid = collections.defaultdict(list)
            for idx, (_, (x0, x1, y0, y1, z0, z1)) in enumerate(items):
                ix0, ix1 = math.floor((x0 - tol_m) / cell_m), math.floor((x1 + tol_m) / cell_m)
                iy0, iy1 = math.floor((y0 - tol_m) / cell_m), math.floor((y1 + tol_m) / cell_m)
                iz0, iz1 = math.floor((z0 - tol_m) / cell_m), math.floor((z1 + tol_m) / cell_m)
                if (ix1 - ix0 + 1) * (iy1 - iy0 + 1) * (iz1 - iz0 + 1) > 512:
                    grid[("LARGE",)].append(idx)
                else:
                    for gx in range(ix0, ix1 + 1):
                        for gy in range(iy0, iy1 + 1):
                            for gz in range(iz0, iz1 + 1):
                                grid[(gx, gy, gz)].append(idx)
            adj = [set() for _ in range(n)]
            large_idxs = grid.pop(("LARGE",), [])
            def _connect_if_near(i, j):
                x0, x1, y0, y1, z0, z1 = items[i][1]
                ax0, ax1, ay0, ay1, az0, az1 = items[j][1]
                dx = max(0.0, max(x0 - ax1, ax0 - x1))
                dy = max(0.0, max(y0 - ay1, ay0 - y1))
                dz = max(0.0, max(z0 - az1, az0 - z1))
                if (dx * dx + dy * dy + dz * dz) <= (tol_m * tol_m):
                    adj[i].add(j)
                    adj[j].add(i)
            for bucket in grid.values():
                if len(bucket) > 1:
                    for bi in range(len(bucket)):
                        u = bucket[bi]
                        for bj in range(bi + 1, len(bucket)):
                            _connect_if_near(u, bucket[bj])
            for u in large_idxs:
                for v in range(n):
                    if u != v:
                        _connect_if_near(u, v)
            vis = [False] * n
            comps = []
            for i in range(n):
                if vis[i]:
                    continue
                q = collections.deque([i])
                vis[i] = True
                csize = 0
                while q:
                    u = q.popleft()
                    csize += 1
                    for v in adj[u]:
                        if not vis[v]:
                            vis[v] = True
                            q.append(v)
                comps.append(csize)
            if len(comps) > 1:
                msg = f"{grp}: {len(comps)} bbox-proximity components (largest {max(comps)}/{n} segments at <=250mm gap)"
                conn_issues.append(msg)
                warnings.append(f"{label}: IFC connectivity warning (heuristic): {msg}")
        if failed_ids:
            critical_findings.append(
                f"{label}: IFC geometry build failed on {len(failed_ids)}/{len(products)} products (cannot certify 0 clashes): {'; '.join(failed_ids[:8])}"
            )
        conn_note = f" | CONN_WARN={len(conn_issues)} ({'; '.join(conn_issues[:4])})" if conn_issues else ""
        if clashes:
            sample = "; ".join(clashes[:16])
            more = f" (+{len(clashes)-16} more)" if len(clashes) > 16 else ""
            critical_findings.append(f"{label}: {len(clashes)} all-IfcProduct 3D BVH clash(es): {sample}{more}")
            return f" [IFC: indexed {len(indexed)}/{len(products)} | CRITICAL BVH CLASHES={len(clashes)}: {sample}{more}{conn_note}]"
        if not indexed and products:
            critical_findings.append(f"{label}: 0/{len(products)} IFC products indexed")
        return f" [IFC: indexed {len(indexed)}/{len(products)} | failed={len(failed_ids)} | BVH CLASHES=0{conn_note}]"
    except Exception as e:
        warnings.append(f"{label}: IFC audit unavailable ({type(e).__name__}: {str(e)[:120]})")
        return f" [IFC inspect note: {type(e).__name__}: {str(e)[:120]}]"

ifc_paths = []
py_ifc_generators = []
seen_inodes = set()
for root in roots:
    if not os.path.isdir(root):
        continue
    for dp, dns, fns in os.walk(root):
        dns[:] = [d for d in dns if d not in (".git", "__pycache__", "node_modules", ".venv")]
        for fn in fns:
            p = os.path.join(dp, fn)
            try:
                st = os.stat(p)
            except OSError:
                continue
            prev = baseline.get(p)
            if prev is None or prev[0] != st.st_size or int(prev[1]) != int(st.st_mtime):
                inode_key = (st.st_dev, st.st_ino)
                if inode_key in seen_inodes:
                    continue
                seen_inodes.add(inode_key)
                status = "NEW" if prev is None else "MOD"
                note = ""
                if st.st_size <= 50 * 1024 * 1024:
                    try:
                        hashes[p] = sha256_file(p)
                    except Exception:
                        pass
                if st.st_size == 0:
                    critical_findings.append(f"{p}: deliverable file is 0 bytes (empty)")
                    note = " [CRITICAL: EMPTY FILE]"
                elif p.endswith(".zip"):
                    try:
                        with zipfile.ZipFile(p) as zf:
                            bad = zf.testzip()
                            infos = zf.infolist()
                            names = [zi.filename for zi in infos]
                            if bad:
                                critical_findings.append(f"{p}: ZIP corrupt member {bad}")
                                note = f" [ZIP CORRUPT: {bad}]"
                            elif not names:
                                critical_findings.append(f"{p}: ZIP archive is empty")
                                note = " [ZIP EMPTY]"
                            else:
                                sub_notes = []
                                extracted_bytes = 0
                                MAX_EXTRACT_BYTES = 100 * 1024 * 1024
                                with tempfile.TemporaryDirectory() as td:
                                    for zi in infos[:100]:
                                        nm = zi.filename
                                        if zi.is_dir() or nm.startswith("/") or ".." in nm.split("/"):
                                            continue
                                        lbl = f"{p}::{nm}"
                                        if zi.file_size == 0:
                                            critical_findings.append(f"{lbl}: 0-byte file inside ZIP")
                                            continue
                                        if not nm.endswith((".xlsx", ".pdf", ".dxf", ".ifc")):
                                            continue
                                        if extracted_bytes + zi.file_size > MAX_EXTRACT_BYTES:
                                            warnings.append(f"{p}: ZIP extraction byte cap (100 MiB) reached; remaining entries skipped")
                                            break
                                        extracted_bytes += zi.file_size
                                        ep = os.path.join(td, f"m_{len(sub_notes)}_{os.path.basename(nm)}")
                                        with zf.open(zi) as src, open(ep, "wb") as dst:
                                            dst.write(src.read())
                                        if nm.endswith(".xlsx"):
                                            sub_notes.append(nm + audit_xlsx(ep, lbl))
                                        elif nm.endswith(".pdf"):
                                            sub_notes.append(nm + audit_pdf(ep, lbl))
                                        elif nm.endswith(".dxf"):
                                            sub_notes.append(nm + audit_dxf(ep, lbl))
                                        elif nm.endswith(".ifc"):
                                            sub_notes.append(nm + audit_ifc(ep, lbl))
                                if len(infos) > 100:
                                    warnings.append(f"{p}: ZIP contains {len(infos)} members; audited first 100")
                                detail = (" | " + "; ".join(sub_notes)) if sub_notes else ""
                                note = f" [ZIP OK: {len(names)} files: {', '.join(names[:20])}{detail}]"
                    except Exception as e:
                        critical_findings.append(f"{p}: ZIP open error: {e}")
                        note = f" [ZIP ERROR: {e}]"
                elif p.endswith(".json"):
                    try:
                        json.load(open(p))
                        note = " [JSON OK]"
                    except Exception as e:
                        critical_findings.append(f"{p}: JSON parse error: {e}")
                        note = f" [JSON ERROR: {e}]"
                elif p.endswith(".xlsx"):
                    note = audit_xlsx(p, p)
                elif p.endswith(".pdf"):
                    note = audit_pdf(p, p)
                elif p.endswith(".dxf"):
                    note = audit_dxf(p, p)
                elif p.endswith(".ifc"):
                    note = audit_ifc(p, p)
                    ifc_paths.append(p)
                elif p.endswith(".py"):
                    try:
                        py_src = open(p, encoding="utf-8", errors="replace").read()
                        if "ifcopenshell" in py_src and "if __name__" in py_src:
                            py_ifc_generators.append(p)
                    except Exception:
                        pass
                changed_entries.append(f"- [{status}] {p} ({st.st_size} bytes){note}")

# Deterministically execute deduplicated modified Python IFC generators (bounded time & output)
import subprocess
audited_from_py = False
for gen_p in py_ifc_generators[:2]:
    try:
        with tempfile.TemporaryDirectory(prefix="ple_gen_") as gtd:
            out_ifc = os.path.join(gtd, "audit_exec.ifc")
            out_log = os.path.join(gtd, "gen.log")
            with open(out_log, "wb") as lf:
                r_exec = subprocess.run(
                    ["python3", gen_p, out_ifc],
                    cwd=os.path.dirname(gen_p) or ".",
                    stdout=lf,
                    stderr=subprocess.STDOUT,
                    timeout=35,
                )
            with open(out_log, "rb") as lf:
                lf.seek(0, os.SEEK_END)
                sz = lf.tell()
                lf.seek(max(0, sz - 16384))
                tail_out = lf.read().decode("utf-8", "replace")
            if r_exec.returncode != 0:
                critical_findings.append(
                    f"{gen_p}: IFC generator exited with code {r_exec.returncode}: {tail_out[-240:]}"
                )
                changed_entries.append(f"- [GEN-EXEC-FAIL] {gen_p} (rc={r_exec.returncode})")
            elif os.path.isfile(out_ifc) and os.path.getsize(out_ifc) > 0:
                audited_from_py = True
                changed_entries.append(
                    f"- [GEN-EXEC-IFC] {gen_p} -> {out_ifc} ({os.path.getsize(out_ifc)} bytes){audit_ifc(out_ifc, gen_p)}"
                )
            else:
                warnings.append(f"{gen_p}: generator exited 0 without writing an IFC file to CLI output arg")
    except Exception as e:
        warnings.append(f"{gen_p}: generator audit execution skipped ({type(e).__name__}: {str(e)[:120]})")

# Fallback: also audit any generated preview IFC under /tmp/ple_state if not already audited
if (not audited_from_py and not ifc_paths) and os.path.isdir("/tmp/ple_state"):
    for fn in sorted(os.listdir("/tmp/ple_state")):
        if fn.endswith(".ifc"):
            p = os.path.join("/tmp/ple_state", fn)
            changed_entries.append(f"- [TMP-IFC] {p} ({os.path.getsize(p)} bytes){audit_ifc(p, p)}")

changed_entries.sort()
summary_text = (
    f"Changed/created files ({len(changed_entries)}):\n"
    + ("\n".join(changed_entries[:80]) if changed_entries else "(none detected under /app or /filesystem)")
)
payload = {
    "status": "FAIL" if critical_findings else "PASS",
    "critical_findings": critical_findings,
    "warnings": warnings,
    "changed_count": len(changed_entries),
    "hashes": hashes,
    "report": summary_text,
}
print("AUDIT_JSON_BEGIN")
print(json.dumps(payload, ensure_ascii=False))
print("AUDIT_JSON_END")
PY"""

SNAPSHOT_SCRIPT = r"""python3 - <<'PY'
import os, json
os.makedirs("/tmp/ple_state", exist_ok=True)
snap = {}
for root in ("/app", "/filesystem"):
    if not os.path.isdir(root):
        continue
    for dp, dns, fns in os.walk(root):
        dns[:] = [d for d in dns if d not in (".git", "__pycache__", "node_modules", ".venv")]
        for fn in fns:
            p = os.path.join(dp, fn)
            try:
                st = os.stat(p)
                snap[p] = [st.st_size, int(st.st_mtime)]
            except OSError:
                pass
with open("/tmp/ple_state/initial_snapshot.json", "w") as f:
    json.dump(snap, f)
print(f"snapshotted {len(snap)} files")
PY"""

# Passive full-manifest hash snapshot (zero subprocess execution; covers additions, deletions, >50MiB)
MANIFEST_HASH_SCRIPT = r"""python3 - <<'PY'
import os, json, hashlib
def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()
manifest = {}
for root in ("/app", "/filesystem"):
    if not os.path.isdir(root):
        continue
    for dp, dns, fns in os.walk(root):
        dns[:] = [d for d in dns if d not in (".git", "__pycache__", "node_modules", ".venv")]
        for fn in fns:
            p = os.path.join(dp, fn)
            try:
                st = os.stat(p)
            except OSError:
                continue
            h = sha256_file(p) if st.st_size <= 50 * 1024 * 1024 else None
            manifest[p] = [st.st_size, int(st.st_mtime), h]
print("MANIFEST_JSON_BEGIN")
print(json.dumps(manifest, sort_keys=True))
print("MANIFEST_JSON_END")
PY"""


# ---------------------------------------------------------------------------
# Core Agent & Independent Peer-Review Verifier
# ---------------------------------------------------------------------------


class EngineeringHarness:
  """Drives the Worker loop, multimodal vision, MCP, and Peer-Review Verifier."""

  def __init__(self, session: taskbridge.Session):
    self.session = session
    self.tools: list[dict[str, Any]] = list(BASE_TOOLS)
    if ENABLE_VISION:
      self.tools.append(VISION_TOOL)
    self.verifier_tools: list[dict[str, Any]] = list(VERIFIER_BASE_TOOLS)
    if ENABLE_VISION:
      self.verifier_tools.append(VISION_TOOL)
    self.mcp: dict[str, tuple[MCPServer, dict[str, Any]]] = {}
    self.verifier_mcp_names: set[str] = set()
    self.mcp_section = ""
    self.verifier_mcp_section = ""

    # Conversation & token/cost state (shared across worker + verifier telemetry)
    self.messages: list[dict[str, Any]] = []
    self.prompt_tokens = 0
    self.total_input_tokens = 0
    self.total_output_tokens = 0
    self.total_thinking_tokens = 0
    self.total_cached_tokens = 0
    self.total_cost_usd = 0.0
    self.api_calls = 0
    self.high_effort_turns_left = 4  # initial recon/design turns at peak effort
    self._last_effort = EFFORT
    self.last_complete_summary = ""
    self.mcp_mutated = False

    self.output_ceiling = int(os.environ.get("MAX_OUTPUT_TOKENS", "32000"))
    self.context_window: int | None = None
    self.max_output = self.output_ceiling
    self.token_limit = "max_completion_tokens"
    self.effort_supported = not any(
        m in MODEL.lower() for m in ("gemma", "llama")
    )
    self.responses = MODEL.lower().startswith(RESPONSES_MODELS)
    self.finish_margin = FINISH_MARGIN_SEC
    self.soft_warned = False
    self.pending_images: list[tuple[str, str, str]] = []  # (path, note, data_uri)
    self._recent_batch_sigs: list[str] = []
    self._worker_turns = 0
    self.worker_capped = False

  # ---- Budget & Lifecycle ----

  def budget_exhausted(self) -> bool:
    return MAX_TASK_COST_USD > 0 and self.total_cost_usd >= MAX_TASK_COST_USD

  def should_verify(self) -> bool:
    if not ENABLE_VERIFIER or MAX_VERIFY_ROUNDS <= 0:
      return False
    # Skip peer-review overhead on tiny smoke/MCP check tasks
    if len(self.session.instruction.strip()) < 350:
      return False
    left = self.session.time_left()
    if left is not None and left < VERIFIER_MIN_LEFT_SEC:
      return False
    # Reserve at least 15% of budget so verifier never starves repair/finish
    if MAX_TASK_COST_USD > 0 and self.total_cost_usd >= MAX_TASK_COST_USD * 0.85:
      return False
    return True

  async def run_deterministic_audit(self) -> dict[str, Any]:
    """Always-available $0 deterministic deliverable auditor (independent of LLM verifier)."""
    try:
      res = await self.session.exec(AUDIT_SCRIPT, 120)
    except taskbridge.TaskError as exc:
      return {
          "status": "UNKNOWN",
          "critical_findings": [],
          "warnings": [f"audit exec error: {exc}"],
          "changed_count": 0,
          "hashes": {},
          "report": f"(deterministic audit error: {exc})",
      }
    if res.get("timed_out") or res.get("exit_code") not in (0, None):
      return {
          "status": "UNKNOWN",
          "critical_findings": [],
          "warnings": [
              f"audit exit_code={res.get('exit_code')} timed_out={res.get('timed_out')}"
          ],
          "changed_count": 0,
          "hashes": {},
          "report": clip(res.get("output") or "(audit failed)", 4000),
      }
    out = res.get("output") or ""
    m = re.search(r"AUDIT_JSON_BEGIN\s*(\{.*?\})\s*AUDIT_JSON_END", out, re.S)
    if not m:
      return {
          "status": "UNKNOWN",
          "critical_findings": [],
          "warnings": ["audit output missing JSON envelope"],
          "changed_count": 0,
          "hashes": {},
          "report": clip(out or "(no audit output)", 8000),
      }
    try:
      data = json.loads(m.group(1))
      data["report"] = clip(str(data.get("report") or ""), 12_000)
      return data
    except json.JSONDecodeError as exc:
      return {
          "status": "UNKNOWN",
          "critical_findings": [],
          "warnings": [f"audit JSON decode error: {exc}"],
          "changed_count": 0,
          "hashes": {},
          "report": clip(out, 8000),
      }

  async def run_passive_manifest(self) -> dict[str, list[Any]] | None:
    """Passive full-filesystem manifest (additions/deletions/hashes; zero exec)."""
    try:
      res = await self.session.exec(MANIFEST_HASH_SCRIPT, 45)
    except taskbridge.TaskError:
      return None
    if res.get("timed_out") or res.get("exit_code") not in (0, None):
      return None
    out = res.get("output") or ""
    m = re.search(r"MANIFEST_JSON_BEGIN\s*(\{.*?\})\s*MANIFEST_JSON_END", out, re.S)
    if not m:
      return None
    try:
      return json.loads(m.group(1))
    except json.JSONDecodeError:
      return None

  async def run(self) -> str:
    self.mcp_section = await self.connect_mcp()
    # Always capture initial container filesystem snapshot for $0 deliverable diffing
    try:
      await self.session.exec(SNAPSHOT_SCRIPT, 30)
    except taskbridge.TaskError:
      pass

    left = self.session.time_left()
    self.finish_margin = (
        FINISH_MARGIN_SEC
        if left is None
        else min(FINISH_MARGIN_SEC, max(left, 0) / 4)
    )
    sys_template = SYSTEM_ENGINEER if ENABLE_ENGINEER_PROTOCOL else SYSTEM_BASELINE
    vision_note = ", inspect_image" if ENABLE_VISION else ""
    self.messages = [
        {
            "role": "system",
            "content": sys_template.format(
                workdir=self.session.workdir,
                mcp=self.mcp_section,
                vision_tool=vision_note,
                minutes=int(left / 60) if left else "unlimited",
            ),
        },
        {"role": "user", "content": self.session.instruction},
    ]

    verify_rounds = 0
    det_repairs = 0
    zero_work_nudges = 0
    try:
      while True:
        summary = await self.run_worker_until_stop()
        if not summary:
          summary = self.last_complete_summary or self.session.final_message

        # Always run $0 deterministic audit independently of LLM verifier
        audit = await self.run_deterministic_audit()
        det_crit = audit.get("critical_findings") or []
        await self.session.log(
            f"audit: status={audit.get('status')} changed={audit.get('changed_count')}"
            f" critical={len(det_crit)} warnings={len(audit.get('warnings') or [])}"
        )

        # Clean terminal exit when worker hit a turn/loop cap (no futile repair rounds)
        if self.worker_capped:
          await self.log_telemetry("worker-capped-done")
          return summary

        # Guard against premature narration exits (common in open-weight models
        # that state "I will now..." without emitting a tool call)
        if (
            audit.get("changed_count", 0) == 0
            and not self.mcp_mutated
            and zero_work_nudges < 3
            and len(self.session.instruction.strip()) >= 350
            and not self.budget_exhausted()
            and (self.session.time_left() is None or self.session.time_left() > self.finish_margin + 120)  # type: ignore[operator]
        ):
          zero_work_nudges += 1
          await self.session.log(
              f"harness: premature stop with 0 deliverables on disk; nudging worker ({zero_work_nudges}/3)"
          )
          self.messages.append({
              "role": "user",
              "content": (
                  "You stopped without creating or modifying any deliverable"
                  " files on disk (0 files changed) and without completing any"
                  " MCP application actions. Do NOT narrate plans without tool"
                  " calls — immediately invoke tools (bash, read_file,"
                  " write_file, inspect_image, or MCP tools) to execute your"
                  " work and write every required deliverable to disk."
              ),
          })
          continue

        # Free deterministic repair loop BEFORE spending on LLM peer review
        if (
            det_crit
            and det_repairs < 2
            and not self.budget_exhausted()
            and (self.session.time_left() is None or self.session.time_left() > self.finish_margin + 90)  # type: ignore[operator]
        ):
          det_repairs += 1
          self.high_effort_turns_left = max(self.high_effort_turns_left, 2)
          crit_lines = "\n".join(f"{i+1}. [CRITICAL] {c}" for i, c in enumerate(det_crit[:20]))
          self.messages.append({
              "role": "user",
              "content": (
                  f"Automated deterministic deliverable audit (round {det_repairs}/2)"
                  f" detected {len(det_crit)} blocking defect(s) on disk:\n\n"
                  f"{crit_lines}\n\n"
                  "Fix EVERY deterministic [CRITICAL] defect above, re-verify"
                  " on disk, and reply with your updated final summary."
              ),
          })
          continue

        if verify_rounds >= MAX_VERIFY_ROUNDS or not self.should_verify():
          await self.log_telemetry("done")
          return summary

        verify_rounds += 1
        await self.session.log(
            f"verifier: starting peer-review round {verify_rounds}/{MAX_VERIFY_ROUNDS}"
        )
        verdict = await self.run_peer_review(summary, verify_rounds, audit)
        if verdict is None:
          await self.log_telemetry("verifier-skipped")
          return summary

        if verdict["status"] == "PASS" and audit.get("status") == "PASS" and not det_crit:
          await self.session.log(
              f"verifier: round {verify_rounds} PASSED ({len(verdict['checks_passed'])} checks)"
          )
          await self.log_telemetry("verified-pass")
          return summary
        if verdict["status"] == "PASS" and audit.get("status") != "PASS":
          await self.session.log(
              f"verifier: round {verify_rounds} passed review but deterministic audit status={audit.get('status')}; not certifying verified-pass"
          )
          await self.log_telemetry("audit-incomplete")
          return summary

        issues = [f"[CRITICAL] {x}" for x in verdict["critical"]] + [
            f"[OPTIMIZATION] {x}" for x in verdict["optimization"]
        ]
        if not issues:
          issues = ["[CRITICAL] Independent review could not confirm full compliance; re-verify all deliverables."]
        feedback_text = "\n".join(f"{i+1}. {item}" for i, item in enumerate(issues[:20]))
        await self.session.log(
            f"verifier: round {verify_rounds} FAILED ({len(verdict['critical'])} critical,"
            f" {len(verdict['optimization'])} opt); feeding back to worker"
        )
        if verdict["critical"]:
          self.high_effort_turns_left = max(self.high_effort_turns_left, 2)
        self.messages.append({
            "role": "user",
            "content": (
                f"An independent Peer Reviewer audited your deliverables (round"
                f" {verify_rounds}/{MAX_VERIFY_ROUNDS}) and flagged:\n\n"
                f"{feedback_text}\n\n"
                "Address every [CRITICAL] item (and any high-impact"
                " [OPTIMIZATION] item if time permits). Re-verify your fixes"
                " directly on disk, then reply with your updated final summary."
            ),
        })
    except (openai.APIError, StreamCut, StreamBadRequest, RuntimeError, OSError) as exc:
      await self.session.log(f"harness: outer recovery after {type(exc).__name__}")
      await self.log_telemetry("recovered-error")
      return self.last_complete_summary or self.session.final_message

  async def run_worker_until_stop(self) -> str:
    nudges, head = 0, ""
    while True:
      left = self.session.time_left()
      if left is not None and left < self.finish_margin:
        return await self.finish("Time is almost up.")
      if self.budget_exhausted():
        return await self.finish(
            f"Local dev cost budget (${MAX_TASK_COST_USD:.2f}) reached."
        )
      if MAX_WORKER_TURNS > 0 and self._worker_turns >= MAX_WORKER_TURNS:
        self.worker_capped = True
        return await self.finish(
            f"Worker turn limit ({MAX_WORKER_TURNS}) reached."
        )
      self._worker_turns += 1
      try:
        turn_effort = (
            EFFORT
            if (not ENABLE_ADAPTIVE_EFFORT or self.high_effort_turns_left > 0)
            else ROUTINE_EFFORT
        )
        if self.high_effort_turns_left > 0:
          self.high_effort_turns_left -= 1
        self._last_effort = turn_effort
        reply = await self.complete(
            self.messages, self.tools, effort=turn_effort, head=head
        )
      except OutOfTime:
        return await self.finish(
            "Time is almost up, and the model is not answering."
        )
      except CutOff:
        return await self.finish("Time is almost up.")
      except BudgetExceeded:
        return await self.finish("Cost budget reached.")

      arguments = [parse_arguments(call) for call in reply.calls.values()]
      if reply.text or reply.calls:
        self.messages.append(reply.message())
      text = visible(head + reply.text)

      if not reply.calls:
        if text:
          if reply.finish != "length" and (
              len(text) >= 200 or not self.last_complete_summary
          ):
            self.last_complete_summary = text
          self.session.final_message = self.last_complete_summary or text
        if visible(reply.text) and reply.finish == "length":
          nudges, head = 0, head + reply.text
          self.messages.append({
              "role": "user",
              "content": (
                  f"Your reply was cut off at the {self.max_output}-token"
                  " output limit. Continue where it stopped, and write long"
                  " content to files with write_file rather than in a reply."
              ),
          })
          continue
        if visible(reply.text) or nudges >= 2:
          return text or self.last_complete_summary or self.session.final_message
        nudges += 1
        self.messages.append({
            "role": "user",
            "content": (
                "Continue the task; when all deliverables are verified on disk,"
                " reply with your closing summary."
            ),
        })
        continue

      # Never overwrite last_complete_summary with interim tool-call narration
      if text and not self.session.final_message:
        self.session.final_message = text

      nudges, head = 0, ""
      pre_len = len(self.messages)
      call_list = list(reply.calls.values())
      ok_batch = await self.execute_tool_batch(
          self.messages, call_list, arguments, reply.finish
      )
      # Repetitive tool-call circuit breaker (full canonical args + outputs +
      # pending image paths; detects single repeats AND alternating A/B cycles)
      h = hashlib.sha256()
      for c, a in zip(call_list, arguments):
        h.update(str(c.get("name", "")).encode("utf-8", "replace"))
        h.update(b"\x00")
        canon = json.dumps(a, sort_keys=True, ensure_ascii=False) if isinstance(a, dict) else str(a)
        h.update(canon.encode("utf-8", "replace"))
        h.update(b"\x01")
      for m in self.messages[pre_len:]:
        if m.get("role") == "tool":
          h.update(str(m.get("content") or "").encode("utf-8", "replace"))
          h.update(b"\x02")
      for img_p, img_note, _ in self.pending_images:
        h.update(f"{img_p}:{img_note}".encode("utf-8", "replace"))
        h.update(b"\x03")
      sig = h.hexdigest()[:20]
      mutating_succeeded = ok_batch > 0 and any(
          c.get("name") in ("write_file", "edit_file")
          or (c.get("name") in self.mcp and c.get("name") not in self.verifier_mcp_names)
          for c in call_list
      )
      if mutating_succeeded and sig not in self._recent_batch_sigs:
        self._recent_batch_sigs.clear()
      self._recent_batch_sigs.append(sig)
      if len(self._recent_batch_sigs) > 10:
        self._recent_batch_sigs = self._recent_batch_sigs[-10:]
      sig_count = self._recent_batch_sigs.count(sig)
      ab_cycle_8 = (
          len(self._recent_batch_sigs) >= 8
          and self._recent_batch_sigs[-8] != self._recent_batch_sigs[-7]
          and self._recent_batch_sigs[-8:] == self._recent_batch_sigs[-2:] * 4
      )
      ab_cycle_6 = (
          len(self._recent_batch_sigs) >= 6
          and self._recent_batch_sigs[-6] != self._recent_batch_sigs[-5]
          and self._recent_batch_sigs[-6:] == self._recent_batch_sigs[-2:] * 3
      )
      if sig_count >= 7 or ab_cycle_8:
        self.worker_capped = True
        await self.session.log(
            f"harness: repetitive tool-call loop detected (count={sig_count}/10 ab={ab_cycle_8}); wrapping up"
        )
        return await self.finish("Stopped repetitive tool-call loop.")
      if (sig_count in (4, 5, 6) or ab_cycle_6) and self.messages[-1]["role"] == "tool":
        self.messages[-1]["content"] += (
            f"\n[LOOP DETECTOR: Repetitive tool-call pattern detected"
            f" (repeats={sig_count}/10, cycle={ab_cycle_6}). Stop repeating"
            " immediately — switch strategy, inspect the root error differently,"
            " or write/verify your deliverables and conclude.]"
        )
      left = self.session.time_left()
      if left is not None and self.messages[-1]["role"] == "tool":
        self.messages[-1]["content"] += f"\n[{int(left // 60)} minutes left]"
      if not self.soft_warned and self.messages[-1]["role"] == "tool":
        low_budget = (
            MAX_TASK_COST_USD > 0
            and self.total_cost_usd >= MAX_TASK_COST_USD * 0.70
        )
        low_time = left is not None and left <= max(720, self.finish_margin * 3)
        if low_budget or low_time:
          self.soft_warned = True
          self.messages[-1]["content"] += (
              "\n[PACKAGING ADVISORY: ~25-30% budget/time remaining. Stop"
              " exploratory document reading NOW. Execute your final"
              " build/packaging script immediately to write the COMPLETE"
              " engineered deliverables to their exact required output paths"
              " (overwriting any provisional placeholder), verify them on disk,"
              " and conclude so deterministic audit & peer review can run.]"
          )
      # Flush any queued multimodal images as a user message right after tool batch
      self.flush_pending_images(self.messages)

      if self.prompt_tokens > self.compact_at():
        await self.compact(self.messages)

  # ---- Independent Peer-Review Verifier (Fresh Context, Read-Only Enforced) ----

  async def run_peer_review(
      self, worker_summary: str, round_num: int, audit: dict[str, Any]
  ) -> dict[str, Any] | None:
    """Audits deliverables in a fresh, unbiased read-only conversation."""
    audit_report = audit.get("report") or "(no audit output)"
    pre_manifest = await self.run_passive_manifest()

    # Read worker's Constraint Register & MCP Ledger if present
    state_blocks = []
    for sp, label, cap in (
        ("/tmp/ple_state/constraints.md", "WORKER CONSTRAINT REGISTER", 10_000),
        ("/tmp/ple_state/mcp_ledger.json", "WORKER MCP ACTION LEDGER", 6_000),
    ):
      try:
        raw_s = await self.session.read_file(sp)
        dec_s = raw_s.decode("utf-8", "replace").strip()
        if dec_s:
          state_blocks.append(f"=== {label} ===\n{clip(dec_s, cap)}\n\n")
      except taskbridge.TaskError:
        pass

    v_messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": VERIFIER_SYSTEM + self.verifier_mcp_section,
        },
        {
            "role": "user",
            "content": (
                f"=== TASK INSTRUCTION ===\n{self.session.instruction}\n\n"
                f"=== AUTOMATED DELIVERABLE INVENTORY ===\n{audit_report}\n\n"
                + "".join(state_blocks)
                + f"=== WORKER SUMMARY (Round {round_num}) ===\n{worker_summary}"
            ),
        },
    ]

    # Bound verifier to at most 28 turns and at most 20 minutes
    max_v_turns = 28
    v_success_calls = 0
    v_left_start = self.session.time_left()
    v_deadline_left = (
        max(self.finish_margin + 180, v_left_start - 1200)
        if v_left_start is not None
        else None
    )

    # Isolate prompt_tokens & pending_images from worker conversation
    saved_prompt_tokens = self.prompt_tokens
    saved_pending_images = self.pending_images
    self.pending_images = []
    verdict_out: dict[str, Any] | None = None
    try:
      for turn in range(max_v_turns):
        left = self.session.time_left()
        if left is not None and v_deadline_left is not None and left < v_deadline_left:
          break
        if self.budget_exhausted():
          break
        try:
          reply = await self.complete(
              v_messages,
              self.verifier_tools,
              effort=VERIFIER_EFFORT,
              reserve=max(self.finish_margin, (v_deadline_left or 0)),
              track_prompt_tokens=False,
          )
        except (CutOff, OutOfTime, BudgetExceeded, openai.APIError, StreamCut, StreamBadRequest) as exc:
          await self.session.log(f"verifier: stopped early ({type(exc).__name__})")
          break

        arguments = [parse_arguments(call) for call in reply.calls.values()]
        if reply.text or reply.calls:
          v_messages.append(reply.message())
        if not reply.calls:
          raw_verdict = visible(reply.text)
          parsed = parse_verifier_verdict(raw_verdict)
          if parsed is None:
            if turn < max_v_turns - 1:
              v_messages.append({
                  "role": "user",
                  "content": (
                      "Your response did not include a valid <VERDICT_JSON>"
                      " block. Output ONLY a concise summary ending with"
                      " <VERDICT_JSON>{\"status\": \"PASS\"|\"FAIL\","
                      " \"checks_passed\": [...], \"critical\": [...],"
                      " \"optimization\": [...]}</VERDICT_JSON>."
                  ),
              })
              continue
            break
          if parsed["status"] == "PASS" and v_success_calls < 3:
            if turn < max_v_turns - 1:
              v_messages.append({
                  "role": "user",
                  "content": (
                      f"Rejected PASS: you completed only {v_success_calls}"
                      " successful independent verification tool calls (minimum"
                      " 3 required). Execute independent Python checks on the"
                      " deliverables and governing specs now, then re-issue"
                      " <VERDICT_JSON>."
                  ),
              })
              continue
            # Never silently PASS without >= 3 verified tool calls
            break
          verdict_out = parsed
          break

        ok_count = await self.execute_tool_batch(
            v_messages,
            list(reply.calls.values()),
            arguments,
            reply.finish,
            read_only=True,
        )
        v_success_calls += ok_count
        self.flush_pending_images(v_messages)
        if turn == max_v_turns - 2:
          v_messages.append({
              "role": "user",
              "content": (
                  "Final audit turn: output your structured <VERDICT_JSON>"
                  " block without calling further tools."
              ),
          })
    finally:
      self.prompt_tokens = saved_prompt_tokens
      self.pending_images = saved_pending_images
      # Passive full-manifest immutability check (additions, deletions, >50MiB)
      if pre_manifest is not None:
        post_manifest = await self.run_passive_manifest()
        if post_manifest is None:
          if verdict_out and verdict_out.get("status") == "PASS":
            await self.session.log(
                "verifier: post-review manifest unavailable; invalidating PASS"
            )
            verdict_out = None
        else:
          added = sorted(set(post_manifest) - set(pre_manifest))
          deleted = sorted(set(pre_manifest) - set(post_manifest))
          modified = sorted(
              p for p in (set(pre_manifest) & set(post_manifest))
              if pre_manifest[p] != post_manifest[p]
          )
          if added or deleted or modified:
            await self.session.log(
                f"verifier: IMMUTABILITY VIOLATION added={len(added)}"
                f" deleted={len(deleted)} modified={len(modified)}; invalidating PASS"
            )
            if verdict_out and verdict_out.get("status") == "PASS":
              verdict_out = {
                  "status": "FAIL",
                  "checks_passed": verdict_out.get("checks_passed") or [],
                  "critical": [
                      f"Read-only peer review modified workspace files (added={len(added)}, deleted={len(deleted)}, modified={len(modified)}); re-verify deliverables on disk."
                  ],
                  "optimization": verdict_out.get("optimization") or [],
              }
    return verdict_out

  # ---- Parallel-Safe Tool Execution & Multimodal Vision ----

  async def execute_tool_batch(
      self,
      messages: list[dict[str, Any]],
      calls: list[dict[str, Any]],
      arguments: list[dict[str, Any] | str],
      finish_reason: str | None,
      read_only: bool = False,
  ) -> int:
    read_only_names = {"read_file", "inspect_image", "mcp_find"}
    all_read_only = len(calls) > 1 and all(
        c["name"] in read_only_names and isinstance(a, dict)
        for c, a in zip(calls, arguments)
    )
    ok_count = 0
    if all_read_only:
      sem = asyncio.Semaphore(6)  # stay safely under 8-slot protocol limit

      async def _run_one(c: dict[str, Any], a: dict[str, Any]) -> str:
        async with sem:
          return await self.run_tool(c["name"], a, read_only=read_only)

      results = await asyncio.gather(
          *[_run_one(c, a) for c, a in zip(calls, arguments)]  # type: ignore[arg-type]
      )
      for call, result in zip(calls, results):
        if not result.startswith("error:"):
          ok_count += 1
        messages.append(
            {"role": "tool", "tool_call_id": call["id"], "content": result}
        )
      return ok_count

    for call, args in zip(calls, arguments):
      result = (
          await self.run_tool(call["name"], args, read_only=read_only)
          if isinstance(args, dict)
          else args
      )
      if isinstance(args, dict) and not result.startswith("error:"):
        if call["name"] != "bash" or result.startswith("exit code 0\n"):
          ok_count += 1
      if finish_reason == "length" and isinstance(args, str):
        result += (
            f" Your reply hit the {self.max_output}-token output limit; write"
            " large files in parts."
        )
      messages.append(
          {"role": "tool", "tool_call_id": call["id"], "content": result}
      )
    return ok_count

  def flush_pending_images(self, messages: list[dict[str, Any]]) -> None:
    if not self.pending_images:
      return
    content: list[dict[str, Any]] = []
    for path, note, data_uri in self.pending_images:
      label = f"Image from {path}" + (f" ({note})" if note else "")
      content.append({"type": "text", "text": label})
      content.append({"type": "image_url", "image_url": {"url": data_uri}})
    self.pending_images.clear()
    messages.append({"role": "user", "content": content})
    # Do NOT mutate earlier messages here: mutating older image messages inline
    # invalidates the entire prefix prompt cache (20x cost penalty). Old images
    # are pruned only during single-shot compaction in compact().

  @staticmethod
  def prune_old_images(messages: list[dict[str, Any]], keep: int) -> None:
    img_indices = [
        i
        for i, m in enumerate(messages)
        if m.get("role") == "user"
        and isinstance(m.get("content"), list)
        and any(p.get("type") == "image_url" for p in m["content"])
    ]
    if len(img_indices) <= keep:
      return
    for idx in img_indices[:-keep]:
      labels = [
          p.get("text", "")
          for p in messages[idx]["content"]
          if p.get("type") == "text"
      ]
      messages[idx]["content"] = (
          "[Previously inspected image omitted to save context: "
          + "; ".join(labels)
          + "; call inspect_image again if needed]"
      )

  async def finish(self, why: str) -> str:
    # If we already have a complete checkpoint summary and budget is spent,
    # avoid paying for an expensive final model call.
    if self.budget_exhausted() and self.last_complete_summary:
      await self.log_telemetry("finish-checkpoint")
      return self.last_complete_summary
    self.messages.append({
        "role": "user",
        "content": (
            f"{why} Stop working immediately and answer without tool calls:"
            " summarize every deliverable (exact path), governing numbers, and"
            " verification status concisely."
        ),
    })
    left = self.session.time_left()
    reserve = (
        0 if left is None else left - max(5, taskbridge.time_share(left, 30))
    )
    saved_ceiling = self.output_ceiling
    self.output_ceiling = min(self.output_ceiling, 4096)
    try:
      reply = await self.complete(
          self.messages,
          self.tools,
          effort=ROUTINE_EFFORT,
          tool_choice="none",
          reserve=reserve,
          head="",
          allow_over_budget=True,
      )
      text = visible(reply.text)
    except (CutOff, openai.OpenAIError, OutOfTime, BudgetExceeded, StreamBadRequest, StreamCut):
      text = ""
    finally:
      self.output_ceiling = saved_ceiling
    if text:
      self.last_complete_summary = text
      self.session.final_message = text
    await self.log_telemetry("finish-wrapup")
    return text or self.last_complete_summary or self.session.final_message

  # ---- MCP Connection & On-Demand Catalog ----

  async def connect_mcp(self) -> str:
    for spec in self.session.mcp_servers:
      server = MCPServer(self.session, spec)
      try:
        await server.start()
      except (taskbridge.TaskError, RuntimeError, ValueError) as exc:
        await self.session.log(f"MCP server {server.name} unavailable: {exc}")
        continue
      for t in server.tools:
        name = re.sub(r"[^A-Za-z0-9_-]", "_", f"{server.name}__{t['name']}")
        uname = unique_name(name, self.mcp)
        self.mcp[uname] = (server, t)
        if is_readonly_mcp_tool(uname, t.get("description") or ""):
          self.verifier_mcp_names.add(uname)
      await self.session.log(
          f"MCP server {server.name}: {len(server.tools)} tools"
      )
    if not self.mcp:
      return ""
    functions = [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": (t.get("description") or t["name"])[:1024],
                "parameters": (
                    {
                        k: v
                        for k, v in (t.get("inputSchema") or {}).items()
                        if k != "$schema"
                    }
                    or {"type": "object", "properties": {}}
                ),
            },
        }
        for name, (_, t) in self.mcp.items()
    ]
    ro_functions = [
        fn for fn in functions if fn["function"]["name"] in self.verifier_mcp_names
    ]
    if (
        len(json.dumps(functions)) <= DIRECT_MCP_CHARS
        and len(self.tools) + len(functions) <= MAX_TOOLS
    ):
      self.tools += functions
      self.verifier_tools += ro_functions
      self.verifier_mcp_section = MCP_DIRECT if ro_functions else ""
      return MCP_DIRECT
    self.tools += MCP_CATALOG_TOOLS
    if ro_functions:
      self.verifier_tools += MCP_CATALOG_TOOLS
    servers: dict[str, list[str]] = {}
    ro_servers: dict[str, list[str]] = {}
    for name, (server, _) in self.mcp.items():
      servers.setdefault(server.name, []).append(name)
      if name in self.verifier_mcp_names:
        ro_servers.setdefault(server.name, []).append(name)
    if ro_servers:
      self.verifier_mcp_section = MCP_CATALOG.format(
          catalog="\n".join(
              f"{s}: {', '.join(names)}" for s, names in ro_servers.items()
          )
      )
    return MCP_CATALOG.format(
        catalog="\n".join(
            f"{s}: {', '.join(names)}" for s, names in servers.items()
        )
    )

  def find_mcp(self, query: str) -> str:
    words = [w for w in re.split(r"[^a-z0-9]+", query.lower()) if w]

    def score(item):
      name, (_, t) = item
      text = f"{name} {t.get('description') or ''}".lower()
      return (
          (query == name) * 100
          + sum(w in name.lower() for w in words) * 3
          + sum(w in text for w in words)
      )

    best = [
        item
        for item in sorted(self.mcp.items(), key=score, reverse=True)[:8]
        if score(item) > 0
    ]
    if not best:
      return (
          f"no tool matches {query!r}; available names are listed in the system"
          " prompt"
      )
    found = [
        f"{name}: {(t.get('description') or '')[:400]}\nparameters:"
        f" {json.dumps(t.get('inputSchema') or {})}"
        for name, (_, t) in best
    ]
    while len(found) > 1 and len("\n\n".join(found)) > TOOL_RESULT_CHARS:
      found.pop()
    return "\n\n".join(found)

  # ---- Model Streaming, Retries, Parameter Adaptation & Telemetry ----

  async def complete(
      self,
      messages: list[dict[str, Any]],
      tools: list[dict[str, Any]],
      effort: str,
      tool_choice: str = "auto",
      reserve: float | None = None,
      head: str | None = None,
      track_prompt_tokens: bool = True,
      allow_over_budget: bool = False,
  ) -> Reply:
    if not allow_over_budget and self.budget_exhausted():
      raise BudgetExceeded(f"budget ${MAX_TASK_COST_USD:.2f} exceeded")
    reserve = self.finish_margin if reserve is None else reserve
    waits = iter(RETRY_WAITS)
    remedies = 0
    while True:
      try:
        reply = await self.stream(
            messages, tools, effort, tool_choice, reserve, head
        )
        if reply.finish is None:
          raise StreamCut("the stream ended without a finish reason")
        await self.record(reply, messages, track_prompt_tokens=track_prompt_tokens)
        return reply
      except openai.APIStatusError as exc:
        if exc.status_code == 400 and remedies < 5 and await self.remedy(str(exc), messages):
          remedies += 1
          continue
        if not (exc.status_code in (408, 409, 429) or exc.status_code >= 500):
          raise
        failure: Exception = exc
      except StreamBadRequest as exc:
        if remedies < 5 and await self.remedy(str(exc), messages):
          remedies += 1
          continue
        raise
      except (openai.APIError, StreamCut, OSError) as exc:
        failure = exc
      wait = next(waits, None)
      if wait is None:
        raise failure
      left = self.session.time_left()
      if left is not None and left - wait < reserve:
        await self.session.log(
            f"model call failed ({type(failure).__name__}); no time left to wait"
            f" {wait}s"
        )
        raise OutOfTime(str(failure)[:300]) from failure
      await self.session.log(
          f"model call failed ({type(failure).__name__}); retry in {wait}s"
      )
      await asyncio.sleep(wait)

  async def remedy(self, error: str, messages: list[dict[str, Any]]) -> bool:
    if CONTEXT_FULL.search(error):
      sent, measured = self.max_output, self.learn_context(error)
      if (
          measured
          and self.room() is not None
          and self.room() >= MIN_OUTPUT  # type: ignore[operator]
          and self.output_limit() < sent
      ):
        return True
      return bool(
          await self.compact(messages, force=True)
          or (not measured and self.output_limit() < sent)
          or self.cut_unread(messages)
      )
    return (
        self.use_responses(error)
        or self.use_max_tokens(error)
        or self.drop_effort(error)
        or self.shrink_output(error)
    )

  def use_responses(self, error: str) -> bool:
    if self.responses or not RESPONSES_ONLY.search(error):
      return False
    self.responses = True
    return True

  def use_max_tokens(self, error: str) -> bool:
    if (
        self.token_limit != "max_completion_tokens"
        or "max_completion_tokens" not in error
        or not UNSUPPORTED.search(error)
    ):
      return False
    self.token_limit = "max_tokens"
    return True

  def drop_effort(self, error: str) -> bool:
    if not self.effort_supported or not re.search(
        r"reasoning[._]effort|thinking[\s_.-]?(?:level|budget|config)", error, re.I
    ):
      return False
    self.effort_supported = False
    self._last_effort = ""
    return True

  def shrink_output(self, error: str) -> bool:
    if UNSUPPORTED.search(error):
      return False
    limit = re.search(r"(\d+)\s*\(exclusive\)", error)
    stated = re.search(
        r"at most (\d+)|(\d+), which is the maximum|maximum (?:allowed"
        r" )?(?:number of )?(?:output|completion) tokens (?:is |of )?(\d+)",
        error,
        re.I,
    )
    if limit:
      new = int(limit.group(1)) - 1
    elif stated:
      new = int(next(g for g in stated.groups() if g))
    elif re.search(
        r"max_?(completion_)?tokens|maxOutputTokens|output tokens", error, re.I
    ):
      new = self.max_output // 2
    else:
      return False
    if new >= self.max_output or new < MIN_OUTPUT:
      return False
    self.output_ceiling = new
    return True

  def learn_context(self, error: str) -> bool:
    window, prompt = WINDOW_RE.search(error), PROMPT_RE.search(error)
    if window:
      self.context_window = int(next(g for g in window.groups() if g))
    if prompt:
      self.prompt_tokens = int(next(g for g in prompt.groups() if g))
    return bool(prompt and self.context_window)

  def room(self) -> int | None:
    return (
        self.context_window - self.prompt_tokens - CONTEXT_MARGIN
        if self.context_window
        else None
    )

  def output_limit(self) -> int:
    room = self.room()
    return (
        self.output_ceiling
        if room is None
        else max(MIN_OUTPUT, min(self.output_ceiling, room))
    )

  def compact_at(self) -> int:
    if not self.context_window:
      return COMPACT_AT_TOKENS
    room = min(self.output_ceiling, self.context_window // 2)
    return max(
        self.context_window // 4,
        min(COMPACT_AT_TOKENS, self.context_window - room - CONTEXT_MARGIN),
    )

  @staticmethod
  def estimate_prompt_tokens(messages: list[dict[str, Any]]) -> int:
    total = 0
    for m in messages:
      content = m.get("content")
      if isinstance(content, list):
        for part in content:
          if isinstance(part, dict) and part.get("type") == "image_url":
            total += 1600  # realistic multimodal token footprint (not base64 len)
          else:
            total += len(json.dumps(part)) // 4
        rest = {k: v for k, v in m.items() if k not in ("content", "output_items")}
        total += len(json.dumps(rest)) // 4
      else:
        total += (
            len(json.dumps({k: v for k, v in m.items() if k != "output_items"}))
            // 4
        )
    return total

  async def stream(
      self,
      messages: list[dict[str, Any]],
      tools: list[dict[str, Any]],
      effort: str,
      tool_choice: str,
      reserve: float,
      head: str | None = None,
  ) -> Reply:
    self._last_effort = effort
    left = self.session.time_left()
    self.max_output = self.output_limit()
    reply = Reply()
    effort_kw = {"reasoning_effort": effort} if (self.effort_supported and effort) else {}

    async def read():
      if self.responses:
        await self.respond(reply, messages, tools, effort, tool_choice)
        return
      stream = await client.chat.completions.create(
          model=MODEL,
          messages=marked(messages),
          tools=tools,
          tool_choice=tool_choice,
          stream=True,
          stream_options={"include_usage": True},
          **effort_kw,
          **{self.token_limit: self.max_output},
      )
      async for chunk in stream:
        reply.usage = chunk.usage or reply.usage
        if not chunk.choices:
          continue
        delta = chunk.choices[0].delta
        reply.finish = chunk.choices[0].finish_reason or reply.finish
        reply.text += delta.content or ""
        reply.reasoning += (
            getattr(delta, "reasoning_content", None)
            or getattr(delta, "reasoning", None)
            or ""
        )
        reply.extra = merged(reply.extra, extra_fields(delta, DELTA_FIELDS))
        for part in delta.tool_calls or []:
          reply.add_call(part)

    try:
      await asyncio.wait_for(read(), None if left is None else max(1, left - reserve))
    except (asyncio.TimeoutError, asyncio.CancelledError) as exc:
      if head is not None:
        self.session.final_message = (
            visible(head + reply.text) or self.session.final_message
        )
      if isinstance(exc, asyncio.CancelledError):
        raise
      raise CutOff() from None
    except openai.APIError as exc:
      said = {
          "message": getattr(exc, "message", None) or str(exc),
          "type": getattr(exc, "type", None),
          "code": getattr(exc, "code", None),
      }
      if isinstance(exc, openai.APIStatusError) or isinstance(
          stream_error(said), StreamCut
      ):
        raise
      raise StreamBadRequest(said["message"]) from exc

    for n, call in reply.calls.items():
      call["id"] = call["id"] or f"call_{n}_{len(messages)}"
      call["name"] = call["name"].split("<|")[0].strip()
    return reply

  async def respond(
      self,
      reply: Reply,
      messages: list[dict[str, Any]],
      tools: list[dict[str, Any]],
      effort: str,
      tool_choice: str,
  ) -> None:
    stream = await client.responses.create(
        model=MODEL,
        input=response_input(messages),
        tools=[
            {"type": "function", **t["function"], "strict": False} for t in tools
        ],
        tool_choice=tool_choice,
        stream=True,
        store=False,
        include=["reasoning.encrypted_content"],
        max_output_tokens=self.max_output,
        **({"reasoning": {"effort": effort}} if (self.effort_supported and effort) else {}),
    )
    async for event in stream:
      kind = getattr(event, "type", "")
      if kind == "response.output_text.delta":
        reply.text += event.delta or ""
      elif kind in ("error", "response.failed"):
        raise stream_error(
            getattr(getattr(event, "response", None), "error", None) or event
        )
      elif kind in ("response.completed", "response.incomplete"):
        done = event.response
        items = [i.model_dump(exclude_none=True) for i in done.output or []]
        reply.extra = {"output_items": items}
        reply.text = "".join(
            part.get("text", "")
            for item in items
            if item.get("type") == "message"
            for part in item.get("content") or []
            if part.get("type") == "output_text"
        )
        for item in items:
          if item.get("type") == "function_call":
            reply.calls[len(reply.calls)] = {
                "id": item.get("call_id") or "",
                "name": item.get("name") or "",
                "arguments": item.get("arguments") or "",
                "extra": {},
                "function_extra": {},
            }
        reply.usage = chat_usage(done.usage)
        reason = getattr(done.incomplete_details, "reason", None)
        if kind == "response.completed":
          reply.finish = "tool_calls" if reply.calls else "stop"
        else:
          reply.finish = reason if reason == "content_filter" else "length"

  async def record(
      self,
      reply: Reply,
      messages: list[dict[str, Any]],
      track_prompt_tokens: bool = True,
  ) -> None:
    self.api_calls += 1
    if reply.usage is None:
      if track_prompt_tokens:
        self.prompt_tokens = self.estimate_prompt_tokens(messages)
      return
    if track_prompt_tokens:
      self.prompt_tokens = reply.usage.prompt_tokens or 0
    await self.report(reply)

  async def report(self, reply: Reply) -> None:
    usage = reply.usage
    if usage is None:
      return
    pt = usage.prompt_tokens or 0
    ct = usage.completion_tokens or 0
    cached = (
        getattr(
            getattr(usage, "prompt_tokens_details", None), "cached_tokens", 0
        )
        or 0
    )
    comp_details = getattr(usage, "completion_tokens_details", None)
    reasoning_toks = getattr(comp_details, "reasoning_tokens", 0) or 0
    total_toks = getattr(usage, "total_tokens", 0) or 0
    # Never double-count reasoning_tokens when already included in completion_tokens
    unreported = max(0, total_toks - pt - ct) if total_toks else 0
    hidden_thinking = unreported
    billed_ct = ct + hidden_thinking
    base_url = (os.environ.get("MODEL_BASE_URL") or "").lower()
    # Direct AI Studio OpenAI-compat omits Gemini 4 thoughts tokens from usage
    if (
        hidden_thinking == 0
        and reasoning_toks == 0
        and "gemini-4" in MODEL.lower()
        and "generativelanguage.googleapis.com" in base_url
        and self.effort_supported
        and self._last_effort in ("high", "medium", "max")
    ):
      mult = 1.35 if self._last_effort in ("high", "max") else 0.75
      hidden_thinking = int(ct * mult)
      billed_ct = ct + hidden_thinking
    self.total_input_tokens += pt
    self.total_output_tokens += ct
    self.total_thinking_tokens += hidden_thinking
    self.total_cached_tokens += cached
    self.total_cost_usd += estimate_call_cost_usd(MODEL, pt, billed_ct, cached)
    await self.session.usage(MODEL, pt, ct, cached)

  async def log_telemetry(self, stage: str) -> None:
    cache_pct = (
        100.0 * self.total_cached_tokens / self.total_input_tokens
        if self.total_input_tokens
        else 0.0
    )
    await self.session.log(
        f"telemetry[{stage}]: calls={self.api_calls} in={self.total_input_tokens}"
        f" cached={self.total_cached_tokens} ({cache_pct:.1f}%)"
        f" out={self.total_output_tokens} think~={self.total_thinking_tokens}"
        f" est_cost=${self.total_cost_usd:.3f}"
    )

  # ---- Container Tools ----

  async def run_tool(
      self, name: str, args: dict[str, Any], read_only: bool = False
  ) -> str:
    # Content-free telemetry (never log raw hidden-task file contents/emails)
    arg_meta = {k: len(str(v)) for k, v in args.items()} if isinstance(args, dict) else {}
    role_tag = "verifier:" if read_only else "worker:"
    await self.session.log(f"{role_tag}{name} args_len={arg_meta}")
    try:
      if name == "mcp_call":
        name, args = str(args.get("tool", "")), args.get("arguments") or {}
        args = json.loads(args) if isinstance(args, str) else args
        if name not in self.mcp:
          return f"error: no tool named {name!r}; use mcp_find"
      if name in self.mcp:
        if read_only and name not in self.verifier_mcp_names:
          return f"error: read-only peer reviewer cannot invoke mutating MCP tool {name!r}"
        if not read_only and name not in self.verifier_mcp_names:
          self.mcp_mutated = True
        server, t = self.mcp[name]
        return clip(await server.call(t["name"], args))
      if name == "mcp_find":
        return self.find_mcp(str(args.get("query", "")))
      if read_only and name in ("write_file", "edit_file"):
        return f"error: read-only peer reviewer cannot invoke {name!r}"
      handler = {
          "bash": self.bash,
          "read_file": self.read_file,
          "write_file": self.write_file,
          "edit_file": self.edit_file,
          "inspect_image": self.inspect_image,
      }.get(name)
      return (
          clip(await handler(**args))
          if handler
          else f"error: there is no tool named {name}"
      )
    except taskbridge.TaskError as exc:
      return f"error: {exc}"
    except (
        AttributeError,
        KeyError,
        TypeError,
        ValueError,
        RuntimeError,
    ) as exc:
      return f"error: {type(exc).__name__}: {exc}"

  def path(self, path: str) -> str:
    return (
        path
        if path.startswith("/")
        else posixpath.join(self.session.workdir, path)
    )

  async def bash(self, command: str, timeout_sec: int = 120) -> str:
    cap = int(self.session.limits.get("exec_timeout_sec") or 600)
    left = self.session.time_left()
    if left is not None:
      cap = min(cap, max(1, int(left - self.finish_margin)))
    result = await self.session.exec(
        command, taskbridge.positive_int(timeout_sec, 120, cap)
    )
    note = " (timed out)" if result.get("timed_out") else ""
    return (
        "exit code"
        f" {result['exit_code']}{note}\n{result['output'] or '(no output)'}"
    )

  async def read_file(
      self,
      path: str,
      start_line: int | None = None,
      num_lines: int | None = None,
  ) -> str:
    data = await self.session.read_file(self.path(path))
    mime = detect_image_mime(data)
    if mime:
      if ENABLE_VISION:
        return (
            f"{path} is an image ({mime}, {len(data)} bytes); call"
            f" inspect_image(path={path!r}) to view it."
        )
      return f"{path} is a binary image ({mime}, {len(data)} bytes)."
    if b"\0" in data[:8192]:
      return (
          f"{path} is a binary file ({len(data)} bytes); inspect it with bash"
          " (python3, pdftoppm, unzip -l, openpyxl, python-docx, ifcopenshell)."
      )
    text = data.decode("utf-8", "replace")
    if not text:
      return "(empty file)"
    if start_line is not None or num_lines is not None:
      lines = text.splitlines()
      s = max(1, int(start_line or 1))
      n = max(1, int(num_lines or 400))
      sliced = lines[s - 1 : s - 1 + n]
      return (
          f"[{path}: lines {s}-{s + len(sliced) - 1} of {len(lines)}]\n"
          + "\n".join(f"{s + i}: {ln}" for i, ln in enumerate(sliced))
      )
    return text

  async def inspect_image(self, path: str, note: str = "") -> str:
    if not ENABLE_VISION:
      return "error: vision inspection is disabled in this configuration."
    data = await self.session.read_file(self.path(path))
    mime = detect_image_mime(data)
    if not mime:
      return (
          f"error: {path} is not a supported PNG/JPEG/GIF/WEBP image. If it is"
          " a PDF, render pages to PNG first via pdftoppm -png -r 150 or"
          " pymupdf in bash."
      )
    if len(data) > MAX_IMAGE_BYTES:
      return (
          f"error: {path} is {len(data)} bytes (> {MAX_IMAGE_BYTES} bytes);"
          " resize/downscale it with Python PIL or lower DPI (e.g. -r 120)"
          " before calling inspect_image."
      )
    b64 = base64.b64encode(data).decode("ascii")
    self.pending_images.append((path, note, f"data:{mime};base64,{b64}"))
    return (
        f"Loaded {path} ({mime}, {len(data)} bytes) for visual inspection in"
        " the following message."
    )

  async def write_file(
      self, path: str, content: str, append: bool = False
  ) -> str:
    size = await self.session.write_file(
        self.path(path), content, append=parse_bool(append)
    )
    return f"{path} now holds {size} bytes"

  async def edit_file(
      self, path: str, old_text: str, new_text: str, replace_all: bool = False
  ) -> str:
    do_all = parse_bool(replace_all)
    text = (await self.session.read_file(self.path(path))).decode("utf-8")
    count = text.count(old_text) if old_text else 0
    if count == 0:
      return f"error: old_text was not found in {path}"
    if count > 1 and not do_all:
      return (
          f"error: old_text occurs {count} times in {path}; add context to make"
          " it unique, or set replace_all"
      )
    await self.session.write_file(
        self.path(path),
        text.replace(old_text, new_text, -1 if do_all else 1),
    )
    return f"replaced {count if do_all else 1} occurrence(s) in {path}"

  # ---- Cache-Preserving Single-Shot Context Compaction ----

  @staticmethod
  def unread(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    last = max(
        (n for n, m in enumerate(messages) if m["role"] == "assistant"),
        default=0,
    )
    return [m for m in messages[last:] if m["role"] == "tool"]

  async def compact(
      self, messages: list[dict[str, Any]], force: bool = False
  ) -> bool:
    """Cache-preserving single-shot compaction (never mutates prefix before summary)."""
    # Economic guard: avoid paying for non-forced compaction near budget/time end
    if not force:
      left = self.session.time_left()
      if left is not None and left < max(480, self.finish_margin * 2):
        return False
      if MAX_TASK_COST_USD > 0 and self.total_cost_usd >= MAX_TASK_COST_USD * 0.85:
        return False
    cut = len(messages) - 6
    while cut > 3 and messages[cut]["role"] == "tool":
      cut -= 1
    if cut >= 10:
      try:
        # Summarize on UNMUTATED messages[:cut] so the 20x prefix cache stays hot!
        notes = await self.stream(
            messages[:cut] + [{"role": "user", "content": SUMMARY_PROMPT}],
            self.tools,
            effort="medium" if "gemini" in MODEL.lower() else EFFORT,
            tool_choice="none",
            reserve=self.finish_margin,
        )
      except (openai.APIError, StreamCut, StreamBadRequest, asyncio.TimeoutError, OSError) as exc:
        await self.session.log(
            f"context: snapshot failed ({type(exc).__name__})"
        )
        notes = None
      if notes is not None:
        self.api_calls += 1
        await self.report(notes)
        text = visible(notes.text) if notes.finish is not None else ""
        if text:
          if notes.finish == "length":
            text += "\n[snapshot truncated at output limit]"
          # Attach on-disk /tmp/ple_state inventory + persistent spec/constraint
          # notes so the worker never re-reads source PDFs/spreadsheets after
          # context compaction.
          persisted_blocks: list[str] = []
          try:
            inv = await self.session.exec(
                "ls -lh /tmp/ple_state 2>/dev/null | head -n 40", 15
            )
            inv_out = (inv.get("output") or "").strip()
            if inv_out:
              persisted_blocks.append(
                  f"--- Existing files in /tmp/ple_state (REUSE; do not re-extract) ---\n{inv_out}"
              )
          except taskbridge.TaskError:
            pass
          for note_path, max_ch in (
              ("/tmp/ple_state/constraints.md", 14_000),
              ("/tmp/ple_state/spec_notes.md", 10_000),
              ("/tmp/ple_state/mcp_ledger.json", 4_000),
          ):
            try:
              raw_n = await self.session.read_file(note_path)
              decoded_n = raw_n.decode("utf-8", "replace").strip()
              if decoded_n:
                persisted_blocks.append(
                    f"--- Persisted {note_path} ---\n{clip(decoded_n, max_ch)}"
                )
            except taskbridge.TaskError:
              pass
          persisted_tail = (
              "\n\n=== PERSISTED ON-DISK ENGINEERING NOTES (DO NOT RE-READ ALREADY EXTRACTED SOURCE DOCS) ===\n"
              + "\n\n".join(persisted_blocks)
              if persisted_blocks
              else ""
          )
          tail_msgs = list(messages[cut:])
          self.prune_old_images(tail_msgs, keep=1)
          messages[:] = (
              messages[:2]
              + [{
                  "role": "user",
                  "content": (
                      "Engineering State Snapshot (earlier turns compacted to"
                      " preserve context & cache efficiency):\n"
                      + text
                      + persisted_tail
                  ),
              }]
              + tail_msgs
          )
          await self.session.log(
              f"context: compacted {cut - 2} messages into state snapshot"
          )
          self.high_effort_turns_left = max(self.high_effort_turns_left, 1)
          self.prompt_tokens = self.estimate_prompt_tokens(messages)
          return True

    # Fallback: trim older read tool outputs only if snapshot wasn't possible
    unread = {id(m) for m in self.unread(messages)}
    results = [(n, m) for n, m in enumerate(messages) if m["role"] == "tool"]
    cuts = 0
    for _, m in results if force else results[:-8]:
      if isinstance(m.get("content"), str) and len(m["content"]) > 600 and id(m) not in unread:
        m["content"] = (
            m["content"][:400]
            + "\n[... trimmed to save context; rerun tool if needed ...]"
        )
        cuts += 1
    if cuts:
      await self.session.log(f"context: trimmed {cuts} old tool results")
      self.prompt_tokens = self.estimate_prompt_tokens(messages)
      return True
    return False

  def cut_unread(self, messages: list[dict[str, Any]]) -> bool:
    unread = [
        m
        for m in self.unread(messages)
        if isinstance(m.get("content"), str)
        and len(m["content"]) > 2 * UNREAD_KEEP
    ]
    if not unread:
      return False
    share = None
    if self.context_window:
      rest = (
          self.estimate_prompt_tokens(messages)
          - sum(len(m["content"]) for m in unread) // 4
      )
      share = (self.compact_at() - rest) * 4 // len(unread)
    for m in unread:
      size = len(m["content"])
      keep = size // 2 if share is None or share >= size - 100 else share
      m["content"] = clip(m["content"], max(UNREAD_KEEP, keep))
    self.prompt_tokens = self.estimate_prompt_tokens(messages)
    return True


async def solve(session: taskbridge.Session) -> str:
  print(
      f"task: workdir={session.workdir}, model={MODEL},"
      f" mcp={len(session.mcp_servers)}, vision={ENABLE_VISION},"
      f" verifier={ENABLE_VERIFIER}, proto={ENABLE_ENGINEER_PROTOCOL}",
      file=sys.stderr,
  )
  return await EngineeringHarness(session).run()
