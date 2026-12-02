# Phase index and dependencies

Sequential gates; previous gate PASS required. Optional deferrals do not waive mandatory checks. Current status lives only in STATE and individual receipts.

| Phase | Prompt file | Goal |
|---|---|---|
| 00 | [ feasibility ](phases/00-feasibility.md) | Feasibility and scope |
| 01 | [ contracts-and-data ](phases/01-contracts-and-data.md) | Canonical schemas and datasets |
| 02 | [ ingestion-and-baselines ](phases/02-ingestion-and-baselines.md) | Safe ingestion and OCR baselines |
| 03 | [ vlm-selection ](phases/03-vlm-selection.md) | Base multimodal inference and model selection |
| 04 | [ finetuning-smoke ](phases/04-finetuning-smoke.md) | Training pipeline and smoke test |
| 05 | [ finetuning-and-validation ](phases/05-finetuning-and-validation.md) | Full local adaptation and validation |
| 06 | [ evidence-and-routing ](phases/06-evidence-and-routing.md) | Grounding and adaptive extraction |
| 07 | [ finance-engine ](phases/07-finance-engine.md) | Deterministic financial rules and reconciliation |
| 08 | [ risk-and-gpu-profiling ](phases/08-risk-and-gpu-profiling.md) | Risk calibration and measured optimization |
| 09 | [ persistence-and-concurrency ](phases/09-persistence-and-concurrency.md) | Database and financial transaction safety |
| 10 | [ api-worker-security ](phases/10-api-worker-security.md) | API, job worker and reliability |
| 11 | [ ui-and-demo ](phases/11-ui-and-demo.md) | Professional product UI and accessible demo |
| 12 | [ hardening-and-ci ](phases/12-hardening-and-ci.md) | Integrated security, reliability and CI |
| 13 | [ final-evaluation ](phases/13-final-evaluation.md) | Frozen held-out benchmark and error analysis |
| 14 | [ portfolio-release ](phases/14-portfolio-release.md) | Final recruiter audit and handover |

Final release requires all mandatory gate receipts, including genuine training and actual held-out results. Reopen affected gates if regressions occur. User can approve narrower scope but cannot relabel missing evidence as complete. Phase 14 ends with COMPLETE.
