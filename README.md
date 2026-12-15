# PLE Engineering Agent Harness (`ple-engineer-harness` v5.2)

An open-source (Apache 2.0), domain-general, audit-first engineering agent harness for **Physical-Engineering's Last Exam (PLE)**. Zero task IDs, zero task-specific branches, and zero API keys in the repository.

## Architecture (`v5.2`)
1. **5-Phase Licensed-Engineer Protocol (`ENABLE_ENGINEER_PROTOCOL`)**: Corpus/revision reconnaissance, explicit Hard/Soft Constraint Register (`/tmp/ple_state/constraints.md`) with document-by-document recall sweeps, unit-tracked Python verification, early-feasible staging (`G=1` before `O'` optimization), and an MCP Action Closure Ledger.
2. **Stage A — Local Deterministic Auditor (0 Model Calls)**: Inode-deduplicated file audit across `/app` and `/filesystem`; isolated temp-dir execution of modified `.py` IFC generators (35s timeout, 16 KB log cap); all-`IfcProduct` 3D BVH clash detection with Geometry Coverage Certificate; spatial-grid BFS bounding-box proximity warning (`<= 250 mm`); bounded ZIP (`<= 100` files / `100 MiB`), XLSX (`#REF!`/`#DIV/0!`), PDF, and DXF validation; up to 2 worker repair loops before peer review.
3. **Stage B — Fresh-Context Peer-Review Verifier (`ENABLE_VERIFIER`, `MAX_VERIFY_ROUNDS`)**: Unbiased review context (`<= 2` rounds, `<= 28` turns/round); explicit write tools removed and MCP tools filtered via a read-only allowlist (`bash` retained for independent Python checks); passive pre/post full-manifest hash check invalidating `PASS` on any workspace mutation; strict `<VERDICT_JSON>` gate requiring `>= 3` successful tool calls and explicit Stage A `PASS`.
4. **Append-Only Cache-Safe Compaction & Adaptive Effort (`COMPACT_AT_TOKENS`, `ENABLE_ADAPTIVE_EFFORT`)**: Strictly append-only conversation prefix during normal turns (`91.8%` weighted cache hit on 24 Hydrogen dev tasks; `91.3%` on 5 Neon tasks; `97.1%` on 3 local Qwen3 tasks); summarizes on the unmutated cached prefix before pruning old images; base64-safe token accounting (`1,600` tok/image); 70% cost / 12-min packaging advisory; protected `last_complete_summary`.
5. **Cross-Model Stability & Telemetry**: OpenAI Chat Completions portability with `drop_effort()` capability negotiation, zero-deliverable premature-stop nudges, optional `MAX_WORKER_TURNS` cap with clean outer-loop termination, canonical-hash repetitive tool-call circuit breaker (single repeats + alternating A/B cycles), live competition-pricing telemetry, and content-free logs.

## Submission & Local Evaluation
- Stage 2 target: `model_api: google-cloud/gemini-4-neon` (`MAX_TASK_COST_USD: "0"`).
- See [`ple_repo/docs/models.md`](https://github.com/google-research/ple/blob/main/docs/models.md) for running `google-cloud/<id>` models locally through `kit/model_proxy/start.sh` backed by Vertex AI.
