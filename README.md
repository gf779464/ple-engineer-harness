# PLE Engineering Agent Harness (`ple-engineer-harness`)

An open-source (Apache 2.0), verification-driven, Pareto-optimized autonomous engineering agent harness for **Physical-Engineering's Last Exam (PLE)**.

## Core Architectural Features
1. **Licensed-Engineer 5-Phase Protocol (`ENABLE_ENGINEER_PROTOCOL`)**: Corpus & revision reconnaissance, explicit hard/soft Constraint Register (`/tmp/ple_state/constraints.md`), code-first dimensional verification, and early-feasible-deliverable staging.
2. **Native Multimodal Drawing Inspection (`ENABLE_VISION`)**: `inspect_image` tool returning PNG/JPEG/GIF/WEBP engineering drawings and rendered PDF sheets as multimodal vision blocks with automatic old-image pruning.
3. **Cache-Preserving Context Strategy (`COMPACT_AT_TOKENS`)**: Strictly append-only conversation prefix during normal turns to maximize 95%-discounted prompt caching; single-shot structured Engineering State Snapshot compaction.
4. **Deterministic Deliverable Audit + Fresh-Context Peer-Review Verifier (`ENABLE_VERIFIER`, `MAX_VERIFY_ROUNDS`, `VERIFIER_EFFORT`)**: Zero-cost filesystem diff & ZIP/JSON integrity check followed by a read-only independent reviewer auditing hard gates (`G=1`), units, revisions, MCP closure, and objective headroom (`O'`).
5. **On-Demand MCP Discovery + Competition Cost Telemetry (`MAX_TASK_COST_USD`)**: Direct MCP registration for small catalogs and `mcp_find`/`mcp_call` search for large world catalogs; live cost tracking against the frozen PLE pricing table.

## Local Development vs Stage 2 Submission
- Stage 2 submission declares `model_api: google-cloud/gemini-4-neon` (zero API keys in repo).
- For local dev on Google AI Studio (`GEMINI_API_KEY` in `../ple_repo/local.env`), switch `model_api` temporarily to `gemini/gemini-4-hydrogen` or `gemini/gemini-4-neon`, then switch back to `google-cloud/gemini-4-neon` before committing for submission.
