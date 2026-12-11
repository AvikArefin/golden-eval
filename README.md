# golden-eval

Standalone hand-authored golden evaluation set for quick smoke-testing of decision models (`noul`, `choice`, `score`).

Zero external dependencies — uses only the Python standard library.

## Usage

```bash
# Export as JSONL (default: golden_eval.jsonl)
python3 build_golden.py

# Export as JSON
python3 build_golden.py --out golden_eval.json --format json
```

## Dataset Summary

- **47 decisions** total:
  - `noul`: 16
  - `choice`: 16
  - `score`: 15
- Each record contains `benchmark`, `case_id`, `decision_id`, `decision_type`, `state`, `instructions`, `candidates`, `probabilities`, `target_index`, `annotation_kind`, and `language`.
