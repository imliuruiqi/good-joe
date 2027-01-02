# Contributing to Joe

Thank you for your interest in contributing! Whether you are fixing a bug, adding a driver or grounder, improving documentation, or sharing an example, we appreciate your help.

## Development Setup

Joe uses Python 3.12+ and [`uv`](https://docs.astral.sh/uv/).

```bash
git clone <your-fork-url>
cd good-joe
uv sync
```

> Base `uv sync` installs **zero PyTorch/CUDA dependencies** and works offline or on CPU-only machines. Only install `--extra molmo-local` if you are working on local `MolmoPoint-GUI-8B` serving.

## Quality Gates

Before opening a pull request, please ensure all quality gates pass:

```bash
uv run ruff check .
uv run mypy src tests
uv run pytest -m "not integration" -q
```

If you are working on live OS / Grounder features and have a local environment set up, you can also run opt-in integration tests:

```bash
uv run pytest -m integration -v -s
```

## Architectural Guidelines

Please review [AGENTS.md](AGENTS.md) and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) before making structural changes. In particular:

1. **Normalized Coordinates Everywhere**: Internal APIs, `Driver`, `Grounder`, `ActionCache`, and `TraceEvent` strictly use `[0.0, 1.0]` normalized coordinates (`NormalizedPoint` / `NormalizedBox`). Only `Driver` implementations convert to physical pixels.
2. **Protocol Decoupling**: Depend on `joe.core.protocols.*` (`Driver`, `MachineProvider`, `Grounder`, `VisionProvider`, `ActionCache`, `ExperienceStore`, `Tracer`, `ConfirmationHook`) rather than concrete implementations.
3. **Strict Typing & Formatting**: `mypy --strict` + `pydantic.mypy` and `ruff` (100-char line length) are enforced in CI.
4. **Never Commit Local State**: Do not commit `.env`, `.joe_cache/`, `.joe_experience/`, or `.joe_traces/`.

## Commit Convention

We use [Conventional Commits](https://www.conventionalcommits.org/):
- `feat:` new feature
- `fix:` bug fix
- `perf:` performance improvement
- `refactor:` code refactoring
- `docs:` documentation updates
- `test:` test additions or fixes
- `chore:` maintenance, CI, packaging
