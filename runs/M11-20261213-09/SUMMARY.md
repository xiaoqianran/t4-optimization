# M11-09 — Four-lane T4 low-bit microbench

- App: ap-VZljNrViZgCDBYfhcqA5vK; four independent tracks executed concurrently on single-use Tesla T4 workers.
- Tracks: W4A16 (24 rows), W4A4 (12), group64 pack/dequant (24), rank-32 low-rank compensation (24).
- Correctness: 84/84 rows have full_correct=true; no bad output elements. Packing rows use byte-exact full correctness and intentionally omit sampled_correct.
- App release: verified stopped; owned container list empty; account-wide container list empty.
- Estimated resource cost: $0.0715946. Actual billed cost unavailable in returned run metadata.
- Original local entrypoint exited 1 because its final gate required sampled_correct on every row. This was a validation-gate defect, not a GPU or numerical failure. record_run.py preserves the original exit code and reports the result-complete/gate-error distinction after the shared gate is fixed.
- Interpretation: synthetic operator microbench only. No production model or end-to-end inference claim. See skills/t4-optimization/references/modal-m11.md.
