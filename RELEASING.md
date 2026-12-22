# Releasing pipecat-fonadalabs

This package is published from GitHub Actions using PyPI Trusted Publishing. No PyPI token is stored in the repository.

## One-time PyPI setup

Because `pipecat-fonadalabs` is not yet on PyPI, add a **pending publisher** from your PyPI account's **Publishing** page with these exact values:

| Field | Value |
| --- | --- |
| PyPI project name | `pipecat-fonadalabs` |
| GitHub owner | `hiyaa-atFonada` |
| Repository | `pipecat-fonadalabs` |
| Workflow filename | `release.yml` |
| Environment | `pypi` |

The pending publisher creates the PyPI project on the first successful upload. Do this before publishing a GitHub release.

## Release

1. Update `version` in `pyproject.toml`, `CHANGELOG.md`, and the README compatibility note when needed.
2. Run `uv sync --group dev`, `uv run python -m pytest -q`, `uv run ruff check`, `uv run ruff format --check`, and `uv build`.
3. Commit and push the release changes. Create a GitHub release with tag `v<version>` (for example, `v0.1.0`) from that commit.
4. Check the **Publish to PyPI** GitHub Actions run and verify the package page on PyPI.
5. Once the release is available, replace the GitHub source install commands in the README and Pipecat docs with `uv add pipecat-fonadalabs` or `pip install pipecat-fonadalabs`.

The workflow checks that the release tag matches the package version, runs tests and lint, builds the wheel and source distribution, then publishes from a separate job with only the OIDC permission needed by PyPI.
