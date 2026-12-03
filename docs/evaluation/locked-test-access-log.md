# Locked test: access log

Every access to the sealed locked test must add one line here before it happens (see `locked-test-access.md`).

| Date (UTC) | Commit | Accessed by | Reason | Receipt |
|---|---|---|---|---|
| — | — | — | No accesses by development code. The set was generated on 2026-12-03. The generator wrote the seed and the files, and read only the development manifests. The read-back check of the seed commitment and the index hash was run after the user approved it; see the row below. | planning/receipts/01.md |
| 2026-12-03T04:11:50Z | c09432ae9b863e9e5737fe1ad502933949a1f712 | Claude Code session, with user approval (option A) | Phase 01 freeze check: recompute the SHA-256 of the sealed seed (after stripping the generator's trailing newline) and of locked-index.jsonl, then compare them with the manifest. Hashes only: no document is read and the seed is not printed. | planning/receipts/01.md |
