# Development Environment Setup

## Required Python version

**Python 3.12**

Check the installed version:

```bash
python3.12 --version
```

If Python 3.12 is not available, install it (Ubuntu/Debian):

```bash
sudo apt update
sudo apt install python3.12 python3.12-venv python3.12-dev
```

---

## Create the virtual environment

From the project root:

```bash
python3.12 -m venv .venv
```

Activate the virtual environment:

```bash
# Linux / macOS
source .venv/bin/activate

# Windows
.venv\Scripts\activate
```

To deactivate:

```bash
deactivate
```

---

## Install dependencies

With the venv active, upgrade `pip` and install the requirements:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

## Verify installation

```bash
python -c "import torch, diffusers, numpy; print('OK')"
```
