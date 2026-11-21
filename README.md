# Reliability-Calibrated QA Pipeline

3-person, 8-week project. FinQA (Person A) + Evidence Inference (Person B) +
shared reliability/calibration framework (Person C). CPU-only, no GPU.

Source of truth for the plan: `docs/locked-pipeline-v2.md` (frozen, not edited
except to append resolution notes for `NULL`s — see `docs/null_resolution_log.md`).

## Repo map

| Path | Owner | Frozen? |
|---|---|---|
| `schema/schema_v2.json` | C | Week 1, no exceptions after |
| `configs/locked_config.yaml` | shared | Values get filled in as each NULL resolves (Week 1) |
| `retrieval/` | shared module, A+B call it | Method locked end of Week 1 |
| `nli/` | C (wrapper only, not domain matching) | Model locked end of Week 1 |
| `llm/extraction.py` | shared module | Confidence method locked pre-Week-1 |
| `person_a_finqa/` | A | — |
| `person_b_ei/` | B | — |
| `calibration/` | C | Calibrator + τ frozen Week 5 |
| `demo/demo.py` | shared, all extend it weekly | Never cut, from Week 1 |
| `docs/null_resolution_log.md` | shared | Every NULL logged here when it resolves |

## Setup (run locally — this environment has no network)

```bash


pip install -r requirements.txt
```

## Non-negotiables (see locked doc Section 4)
- Calibrator + τ touched exactly once (Week 5).
- No fine-tuning of any model, anywhere.
- Test sets touched exactly once, Week 6.
- C never runs A's/B's domain experiments.
- Demo exists and runs from Week 1 onward. It can be ugly. It cannot be absent.
