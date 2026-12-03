# Contributing

```bash
make sync    # uv sync, with the docs group
make check   # ruff, ty, pytest
make docs    # the docs site, in docs/_site
```

The docs pages' outputs are frozen in `docs/_freeze` and committed. Cloudflare Pages builds the site from them with `make docs-pages`, without running any page. So after changing a page, run `make docs` and commit its new frozen output.

To release, bump `version` in `pyproject.toml` and get that commit onto `main` (through a pull request). Then publish a GitHub release from `main` whose tag is that version (`1.2.1`, no `v`). The `release` workflow builds the package, smoke-tests it against laplacekit from PyPI, and publishes it.
