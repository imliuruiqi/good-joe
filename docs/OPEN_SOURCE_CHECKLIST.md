# Iris Open-Source Readiness Checklist

> Track open-source release prep. Check items off before making the repository public.

## P0 — Must-Fix Before Public Push (Legal / Privacy / Safety)

- [x] **Add `LICENSE` file** (Apache-2.0) and add `license`, `license-files`, `keywords`, and `classifiers` to `pyproject.toml`. *(Still to fill once repo/name is finalized: `authors` & `[project.urls]`.)*
- [x] **Remove hardcoded local paths & username**:
  - Replaced `/home/rqliu/models/...` and `/mnt/e/projects/iris/...` in `experiments/grounding_bench/*.py` with `os.environ.get(...)` and `Path(__file__).resolve().parent`.
  - Replaced `E:/projects/iris` and `E:\models\...` across `README.md`, `.env.example`, `docs/GROUNDING_SERVING.md`, `docs/ROADMAP.md`, `docs/research/trycua-comparison.md`, `skills/iris-gui/references/setup.md`, and `tests/unit/test_serving.py`.
- [x] **Audit Git history for secrets & local artifacts**: Verified `.env`, API keys, `.iris_cache/`, `.iris_experience/`, and `.iris_traces/` were never committed. *(Optional before push: decide whether to keep or anonymize commit author email.)*
- [x] **Add `SECURITY.md`**: Documented `dry_run`, fail-safe corner / `Esc` / mouse-takeover interrupts, UAC/UIPI boundaries, `ConfirmationHook`, and responsible disclosure.

## P1 — Effortless Installation & Adoption

- [ ] **Finalize project & PyPI distribution name**: Decide final brand/PyPI name (currently `iris` is taken on PyPI by SciTools Iris), then rename package/CLI/env vars if desired and fill `[project.urls]`.
- [x] **Bundle `skills/iris-gui/` inside the wheel**: Added `hatchling` `force-include` + `importlib.resources` fallback in `src/iris/cli/install_agent.py` (with unit test) so wheel/tool installs work without a local repo checkout.
- [x] **Document CUDA index flexibility & zero-GPU quickstart**: Added zero-GPU base `uv sync` quickstart and `pytorch-cu128` override instructions in `README.md`.
- [ ] **Optional bilingual README**: Decide whether to add `README_zh.md`.

## P2 — Community Polish & v0.1.0 Release

- [ ] **Add visual demo**: Material Design 3 Trace Viewer screenshot + 15-second GIF of 4K desktop/game automation.
- [x] **Add community files & cross-OS CI**: Added `CONTRIBUTING.md`, `CHANGELOG.md`, `.github/ISSUE_TEMPLATE/`, `.github/PULL_REQUEST_TEMPLATE.md`, and `ubuntu-latest` + `windows-latest` CI matrix. *(Add README badges once GitHub repo URL is finalized.)*
- [ ] **Publish `v0.1.0`**: Connect GitHub `origin`, verify `.github/workflows/ci.yml` passes on Ubuntu & Windows, tag `v0.1.0`, and publish GitHub Release.
