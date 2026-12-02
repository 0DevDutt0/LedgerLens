# LedgerLens | Claude Code + Superpowers phase pack

This is a development specification, not an implemented application. Extract the **contents** of this folder into your dedicated LedgerLens repository (existing files: merge, do not overwrite user changes). Keep `CLAUDE.md` at repo root and `planning/` beside it. The first session creates the actual project files. The prompts are the canonical spec; there is deliberately no duplicated master prompt.

## Initial setup
1. Open Claude Code in the repository root. Verify Superpowers is installed/enabled with `/plugin` and check its installed version/skills. If absent, follow its official README. Do not add other plugins/MCP servers unless required.
2. Use `/model` and select an available Haiku model. Use `/effort max` if supported; check the actual effective setting (some versions/administrative caps fall back). Haiku 5.5 supports max according to Anthropic; do not assume older models do. Use `/status` and `/context` if available to inspect model/context. These are interactive commands, not shell commands. Max increases reasoning tokens; it is not a cost cap. Claude usage limits/subscription charges are separate from the project's zero-infrastructure budget.
3. Paste `planning/SESSION_PROMPT.txt` into the chat. It will select phase 00 from `planning/STATE.md`. Approve any required Superpowers design checkpoint, then let it execute the saved plan. Prefer inline execution to avoid duplicate agent context when the installed skill permits it. No need to paste the phase file; Claude reads it from disk.
4. Check the phase receipt: actual PASS/FAIL commands and logs, artifacts, clean checkpoint or recorded dirty diff, next phase. Approve resource-intensive downloads/training only after reviewing estimates.
5. After a safe handoff, run `/clear`, verify model/effort if needed, and paste the same short prompt. If gate is BLOCKED/PARTIAL, resume it, not the next phase. If gate is PASS the recorded active phase points to the next task. Never clear during a running process unless checkpoint and ownership/recovery are known.

## Phase sequence
See `planning/GATES.md`. Phases are small enough for fresh context, not guaranteed to fit one session. For a difficult phase use sub-checkpoints and repeat the same phase after clearing. Prefer a local checkpoint commit when you approve it; no automatic pushes. If worktrees are required by the installed skill, finish or integrate the approved worktree before advancing; record exact branch/path and ensure next session opens that same workspace.

## Token budget
Only persistent rules, active phase, relevant contract sections and current code enter context. Avoid @-including the entire phase directory. Keep full logs in ignored local artifacts; read tails on failures. Keep no full implementation duplicated in plans; use precise interfaces/tests and references. Skills may still add context and subagent costs. `/clear` discards chat context but does not erase usage or guarantee cache savings. Never sacrifice tests or evidence for a smaller context. Haiku max is not a guarantee of correctness; use independent targeted review (a stronger model optionally for finance concurrency, ML methodology or final audit) if a critical gate repeatedly fails. Never change the selected model silently.

## References (workflow, not pinned software dependencies)
- https://github.com/obra/superpowers
- https://code.claude.com/docs/en/model-config
- https://platform.claude.com/docs/en/build-with-claude/effort
- https://claude.com/resources/articles/maximizing-the-value-of-your-claude-code-sessions

## What is not included
No code, model weights, datasets, installed plugin, paid services, actual benchmarks or verified hardware setup. Phase 00 resolves these prerequisites. This pack has been structurally checked, not executed on your laptop.
