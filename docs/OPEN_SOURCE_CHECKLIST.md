# Iris Open-Source Readiness Checklist

> Saved for upcoming open-source release prep. Check items off before making the repository public.

## P0 — Must-Fix Before Public Push (Legal / Privacy / Safety)

- [ ] **Add `LICENSE` file** (Apache-2.0 or MIT) and add `license`, `authors`, `keywords`, `classifiers`, and `[project.urls]` to `pyproject.toml`.
- [ ] **Remove hardcoded local paths & username**:
  - Replace `/home/rqliu/models/...` in `experiments/grounding_bench/*.py` with `os.environ.get("IRIS_MOLMO_MODEL_PATH", ...)` and generic placeholders.
  - Replace `E:/projects/iris` and `E:\models\...` in `README.md`, `skills/iris-gui/references/setup.md`, and `docs/ROADMAP.md` with generic placeholders (`/path/to/iris`, `/path/to/MolmoPoint-GUI-8B`).
- [ ] **Audit Git history for secrets & local artifacts**: Verify `.env`, API keys, `.iris_cache/`, `.iris_experience/`, and `.iris_traces/` were never committed.
- [ ] **Add `SECURITY.md`**: Document `dry_run`, fail-safe corner / `Esc` / mouse-takeover interrupts, UAC boundaries, and responsible disclosure.

## P1 — Effortless Installation & Adoption

- [ ] **Resolve PyPI distribution name**: `iris` is taken on PyPI (SciTools Iris). Choose a unique PyPI name (e.g. `iris-gui` or `iris-vision`) while keeping `import iris` and the `iris` CLI command.
- [ ] **Bundle `skills/iris-gui/` inside the wheel**: Use `hatchling` `force-include` + `importlib.resources` fallback in `src/iris/cli/install_agent.py` so `uv tool install git+...` + `iris install-agent antigravity` works without a local repo checkout.
- [ ] **Document CUDA index flexibility**: Explain how users on CUDA 12.4/12.6 or CPU override `pytorch-cu128` when installing `--extra molmo-local`, and highlight that base `uv sync` has zero PyTorch dependency.
- [ ] **README 30-second Quick Start**: Show zero-GPU/zero-API-key path vs MolmoPoint dual-model path, plus language consistency (`README.md` EN + optional `README_zh.md`).

## P2 — Community Polish & v0.1.0 Release

- [ ] **Add visual demo**: Material Design 3 Trace Viewer screenshot + 15-second GIF of 4K desktop/game automation.
- [ ] **Add community files**: `CONTRIBUTING.md`, `CHANGELOG.md`, `.github/ISSUE_TEMPLATE/`, and README badges (CI, Python 3.12+, License, MCP v2).
- [ ] **Publish `v0.1.0`**: Connect GitHub `origin`, verify `.github/workflows/ci.yml` passes, tag `v0.1.0`, and publish GitHub Release.
