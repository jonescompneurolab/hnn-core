# AGENTS.md

This file provides shared guidance to AI coding agents (GitHub Copilot, Claude Code,
Codex, Cursor, Gemini CLI, etc.) working in this repository. It is the single source of
truth for project-wide agent instructions; tool-specific files such as `CLAUDE.md` only
point here. Personal preferences do not belong in this file: see "AI-assisted
development" in `doc/contributing.md` for where to put local-only configuration.

## Project

`hnn-core` (HNN, the Human Neocortical Neurosolver) is a Python library built on NEURON
for simulating biophysically detailed cortical column models and computing the current
dipoles (MEG/EEG), LFP/CSD, and spiking they produce. It also ships a Jupyter/Voila GUI
(`hnn-gui`). User-facing tutorials and examples live on the separate HNN Textbook
website located at https://jonescompneurolab.github.io/textbook/content/preface.html
built from https://github.com/jonescompneurolab/textbook , not in this repo.

## Commands

Development install is editable from source (`pip install --editable '.[dev]'`). The
NEURON MOD files in `hnn_core/mod/` must be compiled; `setup.py` does this on install via
`nrnivmodl`. After changing any `.mod` file, recompile with `make modl` (and `make clean`
to remove the `x86_64`/`arm64` build dirs).

- `make test` — runs `format-check`, `lint`, `spell`, then the full test suite (non-MPI
  tests in parallel via xdist, then MPI tests serially).
- `make lint` — `ruff check hnn_core`
- `make format-check` / `make format-overwrite` — `ruff format` (default ruff style;
  CI fails on unformatted code, so run `format-overwrite` before committing)
- `make spell` — `codespell`
- Single test: `pytest hnn_core/tests/test_network.py::test_network_models -x`
- Pytest markers (`pytest.ini`): `uses_mpi` (must not run under `-n auto`), `incremental`
  (later tests in a class are skipped once one fails; used for parallel backend tests),
  `duecker` (Duecker ET model tests). CI splits runs with e.g.
  `-m "(not uses_mpi) and (not duecker)" -n auto`, `-m "uses_mpi and (not duecker)"`,
  and `-m "uses_mpi and duecker"`.
- Docs: `make -C doc html` (Sphinx; needs `[docs]` extras).

## Architecture

**Network definition → NEURON instantiation → backend execution → results.**

- `network.py` — `Network` is a pure-Python, picklable description of the model: cell
  templates in `cell_types`, `pos_dict`, `gid_ranges` (contiguous GID blocks per cell
  type and per external drive), `connectivity` (list of `_Connectivity` dicts),
  `external_drives`/`external_biases`, and `rec_arrays` (extracellular electrodes). No
  NEURON objects live here. Drives are added with `add_evoked_drive`,
  `add_poisson_drive`, `add_bursty_drive`, `add_spike_train_drive`, `add_tonic_bias`;
  connections with `add_connection`; `pick_connection` queries connectivity.
- `drives.py` — drive internals: parameter validation, legacy
  `_add_drives_from_params`, and per-cell event-time generation (Poisson, Gaussian,
  bursty) using per-GID seeded RNGs.
- `network_models.py` — factory functions for published models (`neymotin_2020_model`
  is the default; also `law_2021_model`, `calcium_model`, `duecker_ET_model`, and
  the deprecated `jones_2009_model`, which now wraps `neymotin_2020_model`). Each sets `Network._model_variant`, which drives
  model-specific behavior elsewhere (e.g. `MODEL_VARIANT_MAPPING` selects the dipole
  baseline-correction function).
- `cell.py` / `cells_default.py` — `Cell` and `Section` describe morphology,
  mechanisms, and synapses abstractly; `Cell.build()` creates NEURON sections.
  `cells_default.py` contains the concrete pyramidal/basket/human cell templates.
- `params.py` + `param/*.json` — legacy flat parameter files (`default.json` feeds
  `neymotin_2020_model`). `hnn_io.py` handles the newer hierarchical network JSON
  format (`read/write_network_configuration`, `network_to_dict`/`dict_to_network`),
  used by the GUI (`param/neymotin2020_base.json`).
- `network_builder.py` — `NetworkBuilder` is the only place that turns a `Network`
  into live NEURON objects (cells, NetCons, drive VecStims, recordings) on a
  `ParallelContext`, distributing GIDs round-robin across ranks, and aggregates results
  back to rank 0. `_simulate_single_trial` runs one trial and is shared by all backends.
- `parallel_backends.py` — backends are context managers that set a module-global
  `_BACKEND`; `simulate_dipole` (`dipole.py`) dispatches to it, defaulting to
  `JoblibBackend(n_jobs=1)`. `JoblibBackend` parallelizes over trials;
  `MPIBackend` parallelizes over cells within a trial by launching
  `mpiexec ... nrniv -python mpi_child.py`. The parent pickles+base64-encodes the
  `Network` to the child's stdin; child rank 0 writes results to a temp file and
  signals `@data_file:PATH:SIZE@` on stderr; parent replies `@data_received@` on stdin.
  Always `flush()` after writing to these streams. See `doc/contributing.md` "Notes on
  MPI for contributors".
- Results: `dipole.py` (`Dipole`, `simulate_dipole`, baseline correction),
  `cell_response.py` (`CellResponse`: spikes, somatic/section voltages and currents),
  `extracellular.py` (LFP/CSD via `rec_arrays`), `viz.py` (all plotting).
- `optimization/` — `Optimizer` (`general_optimization.py`) with solvers `'bayesian'`
  (scikit-learn GP in `externals/bayesopt.py`), `'cobyla'` (SciPy), and `'cma'`
  (optional `cma` package); objective functions are in `objective_functions.py`.
- `gui/` — ipywidgets/Voila app. `gui.py` is very large; `_viz_manager.py` handles
  plotting panes. Entry point `hnn-gui = hnn_core.gui.gui:launch`.
- `externals/mne.py` — vendored MNE utilities, including `fill_doc`, which expands
  shared docstring parameters defined in `docs.py`'s `docdict`.

## Conventions

- Public API is whatever `hnn_core/__init__.py` exports plus `doc/api.rst`; add new
  public objects to both. Docstrings follow numpydoc.
- Deprecations emit `FutureWarning`.
- Add an entry to `doc/whats_new.md` for user-visible changes.
- Tests: use the network fixtures in `hnn_core/tests/conftest.py`
  (`fix_net_neymotin_2020`, `fix_net_calcium`, `fix_net_law_2021`,
  `fix_net_duecker_ET`, etc.) rather than building networks ad hoc; they are factory
  fixtures called like `net, _ = fix_net_neymotin_2020(reduced=True)`, and can be
  parametrized via `request.getfixturevalue`. The conftest docstring explains usage.
- Changing the default network: edit `hnn_core/param/default.json`, then run
  `make regenerate-network` to rebuild `hnn_core/param/neymotin2020_base.json`, and
  commit both. `make regenerate-duecker-test-data` regenerates Duecker reference
  outputs.
- Commits follow the NumPy commit-message convention (prefix like `BUG:`, `ENH:`,
  `DOC:`, `REF:`, `TST:`, `MAINT:`); PR titles are prefixed `[WIP]` or `[MRG]`.
  History is linear (rebase, squash-merge; no merge commits).
- The Code of Conduct permits AI-assisted contributions only if the contributor
  understands every line; keep changes focused and their descriptions accurate to
  the code.

## Reviewing pull requests

When asked to review a pull request, follow the checklist in
`.github/instructions/code-review.instructions.md`. (GitHub Copilot code review reads
that file directly.)
