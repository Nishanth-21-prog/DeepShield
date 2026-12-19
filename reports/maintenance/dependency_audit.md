# DeepShield — Dependency Audit & Controlled Upgrade Planning

**Audit type:** Read-only dependency audit (no packages installed, upgraded, downgraded, or removed; no tests or model evaluation run)
**Date:** 2026-12-19
**Project:** `~/Projects/DeepShield` — Network Intrusion Detection System (CIC-IDS2017)
**Frozen model:** `lightgbm_unweighted_run2`
**Virtual environment:** `.venv/` (Python 3.14.10)

> Preservation statement: this audit did not retrain any model, modify any
> checkpoint, dataset, preprocessing artifact, final evaluation result, source
> file, or existing dependency manifest. The final test evaluation was not
> accessed or rerun. Nothing was committed or pushed.

---

## 1. Environment summary

| Item | Finding |
|---|---|
| Python executable | `.venv/bin/python` → `/usr/bin/python3.14` (symlink chain `python3.14 → python`) |
| Python version | 3.14.10 (`3.14.10 (main, Nov 4 2026) [GCC 16.2.1]`) |
| Virtual environment | `.venv/`, created with `/usr/bin/python -m venv`; `include-system-site-packages = false`; `home = /usr/bin` |
| Site-packages | `.venv/lib/python3.14/site-packages` |
| Base prefix | `/usr` (system interpreter is the venv's base; system packages are **not** imported) |
| Platform | Arch Linux x86_64, kernel 6.18.68-2-lts |
| pip (in venv) | 26.3 |
| Installed distributions | 121 |
| `pip check` | **Pass** — `No broken requirements found.` |
| Outdated (per `pip list --outdated`) | 38 of 121 |

The venv shell is Fish; all commands in this audit used explicit
`.venv/bin/python` / `.venv/bin/python -m pip` invocations (no activation).

### Existing dependency manifests (preserved, DELTA-ONLY design)

Both manifests are intentionally delta-only and were **not** modified:

- `requirements-lightgbm.txt` — single pin `lightgbm==4.7.0`, installed with
  `--no-deps` into a pre-provisioned venv. It documents the pre-existing
  packages it depends on being present already (numpy 2.5.5, pandas 3.1.1,
  scikit-learn 1.9.1, scipy 1.18.1, joblib 1.6.0, threadpoolctl 3.8.0,
  narwhals 2.29.0). Installing it alone into an empty venv is not sufficient,
  by design.
- `requirements-visualizer.txt` — exact pins `textual==8.2.8`, `rich==15.0.0`,
  `markdown-it-py==4.3.0`, `mdit-py-plugins==0.7.0`, `linkify-it-py==2.2.0`,
  `mdurl==0.1.2`, resolved 2026-12-12 without disturbing
  lightgbm/numpy/pandas/scikit-learn/scipy.

There is no `requirements.txt`, `requirements-dev.txt`, `pyproject.toml`,
`pytest.ini`, or `setup.cfg` in the project root. `frontend/`, `backend/`,
and `experiments/` are empty directories.

Note: the git working tree already contained uncommitted changes before this
audit (including comment updates in `requirements-lightgbm.txt` and
LightGBM source/test changes). Those changes were preserved untouched.

---

## 2. Installed dependency inventory

### 2.1 Actual project imports

An AST scan of all Python under `src/` and `tests/` shows only eight
third-party top-level imports:

| Import | Used by | Notes |
|---|---|---|
| `numpy` | everywhere (39 import sites) | data arrays, validation engine, metrics |
| `pandas` | analysis/preprocessing/evaluation (35) | CSV/split handling |
| `sklearn` | baselines, evaluation metrics (17) | not used by the visualizer inference path directly |
| `torch` | `src/models/deepshield/`, MLP baseline, final PyTorch evaluation (13) | not used by the LightGBM visualizer |
| `lightgbm` | training, final LightGBM evaluation, visualizer CLI (5) | frozen-model inference |
| `textual` | MATRIX visualizer (20) | app, screens, matrix rain |
| `rich` | MATRIX visualizer (8) | rendering/text |
| `joblib` | baselines, evaluation (5) | `.joblib` model loading |

Import smoke test (read-only, in-venv) succeeded for numpy, pandas, scipy,
sklearn, lightgbm, textual, rich, markdown_it, mdit_py_plugins, linkify_it,
torch, and joblib. Import times are unremarkable (torch slowest at ~1.4 s;
lightgbm ~0.1 s).

### 2.2 Direct runtime dependencies (installed versions)

| Package | Version | Role |
|---|---|---|
| lightgbm | 4.7.0 | frozen model (`lightgbm_unweighted_run2`) |
| numpy | 2.5.5 | arrays |
| pandas | 3.1.1 | datasets |
| scikit-learn | 1.9.1 | baselines/metrics |
| scipy | 1.18.1 | lightgbm/sklearn dependency |
| textual | 8.2.8 | MATRIX terminal UI |
| rich | 15.0.0 | terminal rendering |
| markdown-it-py | 4.3.0 | textual/rich transitive (Markdown rendering) |
| mdit-py-plugins | 0.7.0 | textual transitive |
| linkify-it-py | 2.2.0 | via `markdown-it-py[linkify]` |
| mdurl | 0.1.2 | markdown-it-py dependency |
| torch | 2.15.0+cpu | DeepShield/MLP PyTorch models |
| joblib | 1.6.0 | sklearn/lightgbm dependency |

### 2.3 Transitive runtime dependencies

`narwhals 2.29.0` (lightgbm `>=1.15`, scikit-learn `>=2.0.1`),
`threadpoolctl 3.8.0` (sklearn), `cloudpickle 3.1.3` (joblib),
`platformdirs 4.14.7` (textual `>=3.6.0,<5`), `pygments 2.21.0`
(rich/textual `<3.0.0`), `typing_extensions 4.16.0` (textual/torch),
`python-dateutil 4.0.0` (pandas), `six 1.17.0`, plus torch transitives
(`filelock 4.2.4`, `sympy 1.14.0`, `networkx 3.7`, `jinja2 3.1.6`,
`fsspec 2026.9.0`, `MarkupSafe 3.0.4`).

LightGBM's installed metadata requires only `narwhals>=1.15`, `numpy>=1.21.3`,
and `scipy` for its core install (pandas/sklearn are extras in its metadata);
all are satisfied by wide margins.

### 2.4 Notebook / exploration stack (not imported by `src/` runtime paths)

The single notebook `notebooks/01_dataset_exploration.ipynb` imports pandas,
numpy, collections, torch (once), matplotlib (once), and seaborn (once).
The venv additionally contains a full Jupyter stack — jupyterlab 4.6.6,
jupyter_server 2.21.1, ipykernel 7.4.0, ipython 9.18.1, nbconvert 7.17.2,
tornado 6.6.1, notebook_shim, jupyter-events, etc. — plus plotting
(matplotlib 3.11.2, seaborn 0.13.2, pillow 13.0.0, contourpy 1.4.0) and
networking helpers (requests 2.34.2, httpx 0.28.1, urllib3 2.8.0).
Roughly 90 of the 121 installed distributions belong to this stack or its
transitives. They are **not demonstrably unused** (the notebook needs a
kernel to execute), so this audit classifies them INVESTIGATE rather than
REMOVE; a split-venv decision is out of scope here.

`test_environment.py` at the project root imports torch/numpy/pandas/sklearn
and prints versions; it is a manual smoke script, not a pytest test.

---

## 3. Outdated packages

Source: `.venv/bin/python -m pip list --outdated` (38 packages). Only the
project-relevant rows are actionable; the remainder are Jupyter/toolchain
transitives discussed in §2.4.

### 3.1 Project-relevant outdated packages

| Package | Installed | Latest | Release type | Python 3.14 | Compatibility notes |
|---|---|---|---|---|---|
| pandas | 3.1.1 | 3.1.2 | patch | yes (metadata `>=3.11`; dry-run resolves) | Patch-only; `pip install --dry-run pandas==3.1.2` installs only pandas (numpy 2.5.5 satisfies `>=2.3.3`). No known breaking change expected, but pandas touches preprocessing and the visualizer data loader — verify before adopting. |
| scikit-learn | 1.9.1 | 1.10.0 | minor | yes (`>=3.11`; dry-run resolves) | Minor release; deps (numpy/scipy/joblib/narwhals/threadpoolctl) all satisfied by current pins. Risk: historical `.joblib` baselines/metrics behaviour. No benefit identified for the frozen LightGBM path. |
| markdown-it-py | 4.3.0 | 4.4.0 | minor | yes (`>=3.10`; dry-run resolves) | Textual 8.2.8 requires `markdown-it-py[linkify]>=2.1.0` (no upper bound); rich requires `>=2.2.0`. Low direct benefit — Markdown rendering is a textual/rich internal. |
| mdit-py-plugins | 0.7.0 | 0.8.0 | minor | yes (`>=3.10`; dry-run resolves) | Requires `markdown-it-py>=3.0.0,<5.0.0` — compatible with both 4.3.0 and 4.4.0. Upgrade only together with markdown-it-py. |
| linkify-it-py | 2.2.0 | 2.2.3 | patch | yes (`>=3.10`; dry-run resolves) | Pulled in via `markdown-it-py[linkify]`. Bundle with markdown-it-py. |
| narwhals | 2.29.0 | 2.31.0 | minor | yes (`>=3.10`; dry-run resolves alone) | Compat layer for sklearn/lightgbm. No project benefit identified; bundle only if sklearn is upgraded. |
| torch | 2.15.0+cpu | 2.16.0 (PyPI) | minor | see §3.2 | **Do not upgrade via default PyPI** — see below. |
| platformdirs | 4.14.7 | 4.16.0 | minor | yes (dry-run resolves alone) | Textual transitive (`>=3.6.0,<5`). No runtime benefit. |
| wcwidth | 0.9.4 | 0.9.6 | patch | yes (dry-run resolves alone) | In this venv required only by `prompt_toolkit` (IPython), **not** by textual/rich metadata. Notebook-stack relevance only. |

### 3.2 torch — critical flavour finding

The installed torch is `2.15.0+cpu` (CPU wheel). The PyPI `torch==2.16.0`
default wheel is a **CUDA build**: a dry-run resolution would install
cuda-toolkit 13.2.2, cuda-bindings, triton 3.9.0, and 16 `nvidia-*`
packages on top of torch. Adopting it from PyPI would silently change the
installation flavour and balloon the venv. The original `+cpu` wheel source
(index URL) is not documented anywhere in the project. Classification:
**KEEP current; INVESTIGATE only if a torch upgrade is ever required**, and
then only from the documented CPU index with `.pt` checkpoint load tests.

### 3.3 Toolchain / transitive outdated packages (no runtime action recommended)

`pip 26.3 → 26.3.1` (patch), `setuptools 78.1.0 → 84.2.1` (major-range;
torch declares `setuptools>=77.0.3`, no project code imports it),
`packaging 26.3 → 26.4`, `filelock 4.2.4 → 4.7.0` (torch transitive),
`urllib3 2.8.0 → 2.8.1`, `certifi`, `idna`, `charset-normalizer` (patch-level,
requests/jupyter transitives), `PyYAML 6.0.3 → 6.0.5`, `tornado`, `httpx`,
and the Jupyter/IPython stack (`ipython`, `jupyterlab`, `jupyter_server`,
`nbconvert`, `babel`, `fonttools`, `pyparsing`, `soupsieve`,
`prometheus_client`, `terminado`, `mpmath`, `parso`, `jedi`, `debugpy`,
`async-lru`, `ipython_pygments_lexers`).

Security note: the patches for urllib3/certifi/idna are routine maintenance
of network-facing transitives. The MATRIX visualizer and frozen-model
inference path make no network calls; these packages serve only the
notebook/Jupyter stack. If that stack is retained long-term, applying the
patch-level updates inside a *separate* notebook environment is preferable
to touching the runtime venv (see §7).

### 3.4 Already at latest version

Not present in `--outdated`, i.e. installed == latest on the index:
lightgbm 4.7.0, numpy 2.5.5, scipy 1.18.1, textual 8.2.8, rich 15.0.0,
mdurl 0.1.2, joblib 1.6.0, threadpoolctl 3.8.0, pygments 2.21.0,
typing_extensions 4.16.0, matplotlib 3.11.2, seaborn 0.13.2, networkx 3.7,
sympy 1.14.0.

---

## 4. Dependency conflicts

- `pip check` passes: **no broken requirements**.
- Reverse-dependency inspection shows no pin conflicts: textual 8.2.8's
  ranges (`rich>=14.2.0`, `markdown-it-py>=2.1.0`, `platformdirs>=3.6.0,<5`,
  `pygments>=2.19.2,<3.0.0`, `typing-extensions>=4.4.0,<5.0.0`) are all
  satisfied by the pins in `requirements-visualizer.txt`.
- LightGBM 4.7.0 core requirements (`narwhals>=1.15`, `numpy>=1.21.3`,
  `scipy`) are satisfied; its pandas/sklearn support is via extras and is
  not required for the frozen-booster inference path.
- One architectural (not version) tension: a single venv mixes the runtime
  stack with the full Jupyter stack, widening the audit surface. This is a
  hygiene issue, not a conflict.

---

## 5. Python 3.14 compatibility

| Package | Declared `Requires-Python` | Verdict |
|---|---|---|
| lightgbm 4.7.0 | `>=3.10` | OK; imports and loads on 3.14.10 |
| numpy 2.5.5 | `>=3.12` | OK |
| pandas 3.1.1 / 3.1.2 | `>=3.11`; 3.14 needs `numpy>=2.3.3` (have 2.5.5) | OK |
| scikit-learn 1.9.1 / 1.10.0 | `>=3.11` | OK |
| scipy 1.18.1 | `>=3.12`, `numpy<2.8,>=2.0.0` | OK (2.5.5 in range) |
| textual 8.2.8 | `>=3.9,<4.0` | OK |
| rich 15.0.0 | `>=3.9` | OK |
| markdown-it-py 4.3.0 / 4.4.0 | `>=3.10` | OK |
| mdit-py-plugins / linkify-it-py | `>=3.10` | OK |
| torch 2.15.0+cpu | `>=3.11` | OK (installed and importing) |
| networkx 3.7 | `>=3.12, !=3.14.1` | OK on 3.14.10 |
| pytest 9.2.0 (proposed) | resolves on 3.14 (dry-run) | OK |

**LightGBM model loading/prediction:** the visualizer verifies the frozen
checkpoint by SHA-256 (`c8093624…` in `src/visualizer/config.py`) through
`src/visualizer/integrity.py` before any booster load, and
`FrozenModelPredictor` inspects the `predict()` signature defensively
(`num_iteration` handling). This path is version-tolerant by design; the
risk in any lightgbm/numpy/pandas upgrade is prediction drift, which is why
§7 requires a validation-split-only smoke check (never the test split)
after any such change. No prediction was executed during this audit.

**MATRIX startup / rendering:** `src/visualizer/app.py` deliberately defers
importing the inference stack until after the boot marker, since LightGBM
import is the slowest startup step. Textual/rich/markdown upgrades affect
only widget/Markdown rendering (matrix rain uses rich cells/text and
textual widgets); they do not touch inference. Any textual-stack change
must be followed by the synthetic UI tests (pilot-based) in §6.

**Validation engine / intelligence views:** `validation_engine.py` and
`intelligence.py` depend on numpy + the predictor interface only. Their
risk surface is therefore pandas/numpy/lightgbm changes, not textual.

---

## 6. Testing infrastructure gaps

### Current state

- 7 test files in `tests/` (240 `test_*` methods):
  `test_lightgbm_synthetic.py`, `test_lightgbm_final_evaluation.py`,
  `test_visualizer_synthetic.py`, `test_visualizer_ui_synthetic.py`,
  `test_visualizer_v23_synthetic.py`,
  `test_visualizer_matrix_rain_synthetic.py`,
  `test_visualizer_validation_engine.py`.
- All are written in stdlib `unittest` style, including
  `unittest.IsolatedAsyncioTestCase` + Textual `app.run_test()` pilots.
  **No pytest fixtures, plugins, or `conftest.py` exist**; there is no
  `pytest.ini`/`pyproject.toml` configuration.
- **pytest is not installed in `.venv`** (`No module named pytest`;
  `importlib.util.find_spec('pytest')` is `None`).
- Historical traces indicate tests were previously run with a pytest
  9.2.0 interpreter: `__pycache__` files are tagged
  `cpython-314-pytest-9.2.0`, a system `/usr/bin/pytest` 9.2.0 exists, and
  `.pytest_cache/v/cache/lastfailed` lists all 7 test files plus
  `test_environment.py` as failed. The cause of those failures was not
  determined in this audit (likely collection under the system interpreter
  lacking venv packages) and is recorded as an unresolved question.
- No tests were run during this audit, per instructions.

### Recommendation

Add a **dedicated development manifest** (do not add test tools to the
runtime/delta manifests):

```
# requirements-dev.txt  (PROPOSED — not created by this audit)
pytest==9.2.0
```

Evidence: `.venv/bin/python -m pip install --dry-run pytest` resolves to
`pytest-9.2.0` + `iniconfig-2.3.1` + `pluggy-1.7.0` (packaging 26.3 and
pygments 2.21.0 already satisfied), matching the version evidenced by the
historical pycache. No `pytest-asyncio` is needed (tests use
`IsolatedAsyncioTestCase`), and no snapshot plugin is needed (no snapshot
tests exist). Suggested invocation once installed, explicitly excluding
the final-evaluation test file from any audit-phase run:

```
.venv/bin/python -m pytest tests/ \
  --ignore=tests/test_lightgbm_final_evaluation.py -q
```

---

## 7. Upgrade recommendations

Classification legend: **KEEP** = no upgrade needed · **UPGRADE** =
worthwhile compatible update · **INVESTIGATE** = insufficient evidence /
defer · **REMOVE** = demonstrably unnecessary.

| Package | Current | Proposed | Reason | Risk | Priority |
|---|---|---|---|---|---|
| lightgbm | 4.7.0 | 4.7.0 (KEEP) | Already latest; frozen-model compatibility is paramount | — | — |
| numpy | 2.5.5 | 2.5.5 (KEEP) | Already latest | — | — |
| scipy | 1.18.1 | 1.18.1 (KEEP) | Already latest | — | — |
| textual | 8.2.8 | 8.2.8 (KEEP) | Already latest; MATRIX tuned to 8.x APIs | — | — |
| rich | 15.0.0 | 15.0.0 (KEEP) | Already latest | — | — |
| mdurl | 0.1.2 | 0.1.2 (KEEP) | Already latest | — | — |
| joblib / threadpoolctl / pygments / typing_extensions | current | KEEP | Already latest | — | — |
| pandas | 3.1.1 | 3.1.2 (**UPGRADE**, optional) | Patch-only, resolves alone; routine maintenance | Low–Medium (preprocessing/data-loader touchpoints) | P2 |
| pytest (dev) | absent | 9.2.0 (**UPGRADE**, dev-only) | Tests cannot run in venv today; evidenced historical version | Low (dev-only manifest) | **P1** |
| scikit-learn | 1.9.1 | 1.10.0 (INVESTIGATE/defer) | Minor release, no benefit for frozen path; `.joblib` baseline risk | Medium | P3 |
| narwhals | 2.29.0 | 2.31.0 (INVESTIGATE/defer) | Only with sklearn, if ever | Low | P3 |
| markdown-it-py | 4.3.0 | 4.4.0 (INVESTIGATE) | Bundle with mdit/linkify or KEEP; benefit ≈ nil | Low | P3 |
| mdit-py-plugins | 0.7.0 | 0.8.0 (INVESTIGATE) | Bundle with markdown-it-py or KEEP | Low | P3 |
| linkify-it-py | 2.2.0 | 2.2.3 (INVESTIGATE) | Bundle with markdown-it-py or KEEP | Low | P3 |
| platformdirs | 4.14.7 | 4.16.0 (KEEP) | Textual transitive; no benefit | Low | P3 |
| wcwidth | 0.9.4 | 0.9.6 (KEEP) | prompt_toolkit-only in this venv | Low | P3 |
| torch | 2.15.0+cpu | 2.15.0+cpu (KEEP) | PyPI 2.16.0 is a CUDA build (§3.2); +cpu source undocumented | **High if upgraded via PyPI** | — |
| pip / setuptools | 26.3 / 78.1.0 | KEEP | Toolchain only; no project benefit | Medium (setuptools major-range) | P3 |
| urllib3 / certifi / idna / charset-normalizer | current | INVESTIGATE | Patch-level security maintenance for notebook stack only | Low–Medium | P2 (notebook venv) |
| Jupyter stack (~90 pkgs) | various | INVESTIGATE (not REMOVE) | Needed by the exploration notebook; consider separate venv | Medium (split cost) | P3 |
| matplotlib / seaborn | 3.11.2 / 0.13.2 | KEEP | Latest; notebook-only | — | — |

No package is classified REMOVE: every installed distribution is either a
runtime dependency, a runtime transitive, or part of the notebook stack
attached to an existing `.ipynb` notebook.

### Recommended sequence (implementation phase, only after approval)

1. **Freeze baseline:** record `.venv/bin/python -m pip freeze` output and
   confirm the frozen checkpoint SHA-256 (`c8093624…`) before any change.
2. **Dev tooling only:** create `requirements-dev.txt` with `pytest==9.2.0`,
   install into the venv, and run the synthetic suite (excluding
   `tests/test_lightgbm_final_evaluation.py`) to establish a green baseline.
3. **Optional pandas patch (3.1.1 → 3.1.2):** single-package change;
   rerun synthetic tests + validation-split-only visualizer smoke.
4. **Optional markdown bundle:** markdown-it-py 4.4.0 + mdit-py-plugins 0.8.0
   + linkify-it-py 2.2.3 together; rerun UI/rain synthetic tests.
5. **Defer** sklearn 1.10.0 / narwhals 2.31.0 until a concrete need appears.
6. **Never** upgrade torch from default PyPI; **never** blanket-upgrade.

---

## 8. Risks and rollback strategy

### Risks

- **Frozen-model drift:** any lightgbm/numpy/pandas change can subtly alter
  predictions. Mitigation: checkpoint SHA verification already exists;
  additionally compare validation-split predictions/metrics before/after.
  The final test split must never be used for this comparison.
- **torch flavour swap:** PyPI torch would replace the +cpu build with a
  CUDA build (+19 packages, large disk/network cost, possible driver
  expectations). Mitigation: KEEP; document the +cpu index before any change.
- **Pickle compatibility:** historical `.joblib` baselines (random forest,
  SGD, dummy) and `.pt` MLP checkpoints may behave differently under newer
  sklearn/torch. Mitigation: defer sklearn; load-test baselines if changed.
- **Textual rendering regressions:** markdown/textual-stack changes can
  affect MATRIX rain and pilot tests. Mitigation: bundle or KEEP; run
  `test_visualizer_*_synthetic.py` after any change.
- **Working-tree state:** the tree already contains uncommitted changes;
  dependency work must not overwrite them (delta-only manifests preserved).

### Rollback (per change, packages are pinned exactly)

For each single-package or bundled change, rollback is a pinned reinstall
of the prior version, followed by verification:

```fish
# example: rollback of the optional pandas patch
.venv/bin/python -m pip install --no-deps pandas==3.1.1
.venv/bin/python -m pip check
```

`--no-deps` is used for delta-manifest packages to guarantee no other
dependency moves (the same guarantee `requirements-lightgbm.txt` relies on).
After every rollback verify: (1) `pip check` clean, (2) frozen checkpoint
SHA-256 still `c8093624…`, config SHA-256 `9a1c6ddf…`, (3) synthetic test
suite green, (4) MATRIX boot smoke (validation split only). For torch,
rollback additionally requires the original `+cpu` wheel — its source must
be documented **before** any torch change is attempted; until then torch is
effectively non-rollbackable from PyPI, which is itself a reason to KEEP it.

If a full environment must be restored, the baseline from step 1 of §7
(`pip freeze`) plus the two delta manifests reconstruct the runtime stack;
the +cpu torch wheel remains the one external unknown.

---

## 9. Final recommended dependency versions

Runtime (unchanged from current installed state):

| Package | Recommended version |
|---|---|
| lightgbm | 4.7.0 |
| numpy | 2.5.5 |
| pandas | 3.1.1 (3.1.2 optional, P2) |
| scikit-learn | 1.9.1 |
| scipy | 1.18.1 |
| textual | 8.2.8 |
| rich | 15.0.0 |
| markdown-it-py | 4.3.0 |
| mdit-py-plugins | 0.7.0 |
| linkify-it-py | 2.2.0 |
| mdurl | 0.1.2 |
| torch | 2.15.0+cpu |
| joblib | 1.6.0 |

Development (proposed new `requirements-dev.txt`, not yet created):
`pytest==9.2.0` (pulls `iniconfig==2.3.1`, `pluggy==1.7.0`).

### Conclusion

**A blanket upgrade is not justified.** The frozen-model and MATRIX core
dependencies are already at their latest versions, `pip check` is clean,
and every outdated project-relevant package is either patch-level with no
identified benefit (pandas, markdown stack, narwhals, platformdirs) or
actively hazardous to upgrade blindly (torch via PyPI, setuptools).
The single worthwhile action is adding the dev-only pytest pin so the
existing synthetic test suite can run inside `.venv`. All other candidates
are deferred or optional, each behind the per-package rollback procedure
in §8.

### Unresolved questions

1. What index/source provided the installed `torch 2.15.0+cpu` wheel?
   (Required before any torch change can be rolled back.)
2. Why does `.pytest_cache/v/cache/lastfailed` list every test file?
   (Presumed system-interpreter collection; to be confirmed once pytest
   runs in-venv.)
3. Should the Jupyter/notebook stack be split into its own venv, leaving
   `.venv` as a lean runtime environment?
4. Do sklearn 1.10.0 or markdown-it-py 4.4.0 changelogs contain fixes the
   project actually needs? (Not yet reviewed in depth; no need identified.)

---

*Audit method: file inspection, AST import scan, `.venv/bin/python -m pip
list/check/list --outdated`, distribution-metadata inspection, and
`pip install --dry-run` resolutions only. No installs, test runs, model
evaluation, or file modifications were performed as part of the audit.*
