# F003 (open) - validator checks evidence, not the sentence wrapped around it

Found 2026-12-20 while designing the prompt-injection test; a known gap, not a fixed bug.

- **Problem:** a claim is accepted when its evidence checks out (excerpt really is at the cited offsets, candidate
  value matches, skill level correct). The free-text `text` of an LLM claim is only screened for hiring-probability
  language. An LLM could attach a true excerpt to a misleading sentence.
- **Example (constructed):** excerpt "Nice to have: Kubernetes" with text "Kubernetes is essential" is caught only
  because skill claims also check the requirement level; the same trick on a `why_matches` claim is not caught.
- **Mitigations in place:** template text is fixed wording; validator bans probability/guarantee wording; untrusted
  text is fenced in the prompt; LLM output falls back to the template if everything is rejected.
- **Not done:** entailment check of `text` against the excerpt; an LLM path has never run (no provider configured).
- **Regression tests:** `test_prompt_injection_is_fenced_and_never_echoed_by_template`, `test_hiring_probability_claims_rejected`.
