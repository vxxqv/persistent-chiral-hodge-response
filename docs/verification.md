# Verify the project and inspect an example

## Install and check

From the repository root, use Python 3.12. A fresh virtual environment keeps the check independent of other projects.

```bash
python -m venv .venv
# macOS or Linux: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -e '.[test]'
python -m pytest -q tests/test_core.py tests/test_exact_topology.py
```

These tests exercise geometric and topological properties. Reproducing the figures and larger analyses also needs the documented optional dependencies and archived inputs.

## Example

Start with the core and exact-topology tests above. The README distinguishes that check from the full numerical and figure replays.

State the coordinate convention and software versions when reporting a geometric discrepancy. Cite third-party data under their original terms.

For the full workflow and project context, see the [README](../README.md).
