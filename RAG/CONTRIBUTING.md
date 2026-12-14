# Contributing

## Development setup

```bash
python -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install pytest pytest-cov black flake8
```

On Windows, activate the environment with `venv\Scripts\activate`.

## Making changes

- Keep changes focused and backwards-compatible.
- Add tests for new behavior.
- Do not commit virtual environments, local indexes, logs, credentials, or generated data.
- Do not include personal paths or private document content in examples.
- Update [README.md](README.md) when user-facing behavior changes.

## Validation

```bash
python -m pytest tests/ -v
black --check src tests main.py query_interface.py config.py
flake8 src tests main.py query_interface.py config.py --max-line-length=100
```

## Pull requests

Describe the problem, implementation, and tests performed. Keep unrelated changes out of the pull request.
