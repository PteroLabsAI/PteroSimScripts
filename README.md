# PteroSim Scripts

This repository holds **Python scripts, examples, and automation** for PteroSim: RL loops, tooling, and utilities that use the **gRPC Python SDK** (`pterosim`).

Get the simulator from its **[latest release](https://github.com/PteroLabsAI/PteroSim-UAV-Simulator/releases/latest)**: download the build for your OS and read the release notes there.

---

## Table of contents

- [Virtual environment](#virtual-environment-required)
- [Install the `pterosim` package](#install-the-pterosim-package)
- [Get and run PteroSim](#get-and-run-pterosim)
- [Connect from Python](#connect-from-python)
- [Pre-commit hooks (contributors)](#pre-commit-hooks-contributors)

---

## Virtual environment

Virtual environment is required for smooth usage. Create one **in this repo** and activate it before every session.

**Windows — PowerShell**

```powershell
cd your\path\to\PteroSimScripts
python -m venv pterosim-venv
.\pterosim-venv\Scripts\Activate.ps1
```

If activation is blocked by execution policy:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

**Linux / macOS — bash**

```bash
cd your/path/to/PteroSimScripts
python3 -m venv pterosim-venv
source pterosim-venv/bin/activate
```

Deactivate when finished:

```bash
deactivate
```

To **remove** the virtual environment (e.g. recreate from scratch or reclaim disk space), run **`deactivate` first** if the venv is still active (your prompt shows `(pterosim-venv)`). Then delete the `pterosim-venv` folder:

**Windows — PowerShell**

```powershell
cd your\path\to\PteroSimScripts
Remove-Item -Recurse -Force pterosim-venv
```

**Linux / macOS — bash**

```bash
cd your/path/to/PteroSimScripts
rm -rf pterosim-venv
```

---

## Install the `pterosim` package

The Python package ships **inside the unpacked simulator archive**:

**Windows — PowerShell**

```powershell
cd your\path\to\release\PteroSim\Plugins\PteroSimScripting\SDK\python
python -m pip install -U pip
python -m pip install -e .
```

**Linux / macOS — bash**

```bash
cd your/path/to/release/PteroSim/Plugins/PteroSimScripting/SDK/python
python3 -m pip install -U pip
python3 -m pip install -e .
python -m pip install numpy
```

## Get and run PteroSim

1. Open the **[latest PteroSim release](https://github.com/PteroLabsAI/PteroSim-UAV-Simulator/releases/latest)**.
2. Download the asset for your OS and unpack it.
3. **Windows:** from the unpacked folder, run `PteroSim.exe`. **Linux:** run `PteroSim.sh`.
4. Leave it open: the scripts connect to the running simulator.

---

## Connect from Python

With the virtual environment **activated** and PteroSim **running**:

```python
from pterosim import PteroSim

sim = PteroSim("localhost:10010")

```

The port is open only to the computer the simulator runs on. From another computer, forward it over SSH and connect to `localhost` as above:

```bash
ssh -L 10010:127.0.0.1:10010 user@simulator-host
```

The [Python guide](https://pterosimdocs.readthedocs.io/en/latest/python_guide.html) and the [API reference](https://pterosimdocs.readthedocs.io/en/latest/python_api.html) say what a script can do.

---

## Pre-commit hooks (contributors)

Lint/format rules live in a single place — [`.pre-commit-config.yaml`](.pre-commit-config.yaml) (ruff + ruff-format, plus whitespace/EOF/YAML/TOML/AST checks). CI runs the exact same rules via `pre-commit run --all-files`, so what passes locally passes in CI.

Install the hook once (with the venv activated):

```bash
python -m pip install pre-commit
pre-commit install
```

From then on, `git commit` runs the checks automatically. To run them manually across the whole repo:

```bash
pre-commit run --all-files
```
