# bjlkeng.github.io

My Github Pages blog source.  My domain is http://bjlkeng.github.io and
the source for the site can be found in the `source` branch.

## Local development

From this directory (`source/`), run:

```sh
uv run nikola auto
```

Or, from the repository root:

```sh
uv run --directory source nikola auto
```

uv downloads its own Python 3.10 interpreter and manages `.venv/` at the
repository root. No environment activation is needed. Dependencies are declared
in `pyproject.toml` and pinned in `uv.lock`; `requirements.txt` is the historical
Python 3.7 environment snapshot and is not used by uv.

To build without starting the development server, run `uv run nikola build`
from `source/`. To install dependencies without running a command, run `uv sync`
from the repository root.
