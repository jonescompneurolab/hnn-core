---
applyTo: "**"
excludeAgent: "coding-agent"
---

# Pull request review instructions

For AI agents reviewing `hnn-core` pull requests. Besides normal bug finding, every
review must answer the seven questions below, under these headings, in this order. Judge
from the diff itself, not only the PR description. Cite files and lines for each claim.
If you cannot tell, say so; do not guess.

## 1. Does the code do what the description says?

Compare the PR title, description and linked issue with the diff. List any claims that
the diff does not implement, and any changes in the diff that the description does not
mention. Our Code of Conduct treats a strong mismatch as grounds for closing a PR.

## 2. Likelihood of AI authorship

Rate the code and the prose (PR description, docstrings, comments) separately as Low,
Medium or High, and name the signals you saw. Examples: a description claiming things
the code does not do; comments that restate the code; handling for cases that cannot
happen; invented functions or parameters; naming unlike the rest of the codebase;
unrelated edits. No single signal is decisive. This estimate is meant to focus human
review, not to accuse anyone: AI-assisted work is allowed if the contributor understands
every line (see "AI and LLM Policy" in `CODE_OF_CONDUCT.md`).

## 3. Summary

At most 3 sentences, in your own words, describing what the code changes do.

## 4. Does it match the repository's style?

Skip anything `ruff` or `codespell` already enforce. Check for: numpydoc docstrings;
shared parameters documented through `fill_doc` and `docdict` in `hnn_core/docs.py`;
reuse of existing helpers like `_validate_type` and `_check_option` instead of new
equivalents; names that match nearby code; tests that use the factory fixtures in
`hnn_core/tests/conftest.py`; a `doc/whats_new.md` entry for user-visible changes; and
new public objects added to both `hnn_core/__init__.py` and `doc/api.rst`.

## 5. IMPORTANT: Changed assumptions or constraints

List every assumption or constraint the PR changes, or write "None found".

- **API usage:** new or changed defaults; changes to an argument's meaning or units; a
  new required call order; stricter or looser input validation; new return types; or
  different simulation output (dipoles, spikes, LFP, ionic currents, membrane potential, calcium concentration) for the same input and seed.
- **Architecture:** `Network` must stay free of NEURON objects and picklable;
  `NetworkBuilder` is the only code that creates NEURON objects; `gid_ranges` must stay
  contiguous; the parallel backends and the MPI parent/child protocol; whether network
  JSON files and `param/*.json` files written by older versions still load; and any new
  dependencies.

## 6. IMPORTANT: Breaking changes

Answer Yes, No or Possibly, then list each break. Public API means anything exported
from `hnn_core/__init__.py` or listed in `doc/api.rst`. A break is any of:

- a public function, class, parameter or attribute removed or renamed;
- a changed signature or default;
- changed output for existing code;
- a file format older code or files can no longer read;
- support dropped for a Python or NEURON version.

For each break, say whether it first went through a deprecation cycle with a
`FutureWarning`, and whether `doc/whats_new.md` lists it under "Public API Changes" or
"Deprecations".

## 7. IMPORTANT: What should a human read closely?

List the specific parts of the diff that a human reviewer should read line by line
rather than skim, with file and line ranges, and give a one-line reason for each. Point
to code where a mistake would be costly or hard to catch: numerical or biophysical
logic (units, mechanisms, synaptic and connectivity parameters, dipole and LFP
calculations); changes to random seeding or the order in which random numbers are
drawn; MPI, parallel backend or other concurrency code; anything you flagged under
questions 5 or 6; code you could not fully verify; and tests that were loosened, skipped
or whose expected values were changed. Order the list by importance, and keep it short:
if everything is flagged, nothing is. If no part needs special attention, say so.
