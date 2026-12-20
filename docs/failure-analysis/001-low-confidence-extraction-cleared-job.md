# F001 — Low-confidence extraction could clear a job as ELIGIBLE

Found 2026-12-20 while cross-checking the eligibility engine against derived labels
(`scripts/check_engine_vs_labels.py`). Found by the checker, not constructed after the fact; the
triggering job (syn-0905) is a deliberately constructed contradictory listing.

- **User-visible problem:** a remote-only candidate would see a contradictory listing ("fully remote"
  and "must work on-site five days a week") as eligible.
- **Input:** profile `ai_remote_only_2029`, job `syn-0905`.
- **Expected:** NEEDS_VERIFICATION. **Actual:** ELIGIBLE.
- **Root cause:** extraction picked "remote" at confidence 0.4. `_conflict` already downgraded
  low-confidence *rejections*, but `_ok` trusted any matching value regardless of confidence.
- **Fix:** `_ok` returns NEEDS_VERIFICATION when confidence < 0.6 (principle: uncertain is never
  silently positive). Regression: `test_low_confidence_extraction_cannot_clear_a_job`.
- **Before/after:** engine-vs-label disagreements 10 → 9 (hard-rule agreement; templated data only,
  so this is not a quality benchmark).
- **Remaining limitation (F001b, open):** job `syn-0903` states no eligibility information at all and
  the engine returns ELIGIBLE for everyone; the labels (Scenario D) expect NEEDS_VERIFICATION. This is
  a product-policy question (which missing fields are "essential"?), not yet decided or implemented.
