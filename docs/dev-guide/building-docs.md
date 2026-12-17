# Build and maintain the documentation

Install the dependencies used by the [docs workflow][workflow] from the
repository root.

```bash
uv sync --package marin-core --group dev
uv run mkdocs serve
```

Preview the site at <http://127.0.0.1:8000>. MkDocs reads Markdown from
`docs/` and uses the navigation in [`mkdocs.yml`][config]. Add an entry to
that navigation or link the page from an existing one. Use relative links for
pages on the site and GitHub source links for files outside `docs/`.

## Writing documentation

Keep the information readers need to act safely or interpret a result. Link to
the owning guide or source for schemas, defaults and other details maintained
there. Remove temporary plans, repeated instructions and dated status updates.
Preserve findings and reproducibility limits in [experiment records](experiment-records.md)
or the issue or report that owns them.

Use the [writing guides](writing-style/index.md) for tutorials, reference pages
and reports. For API documentation, follow the [coding standards](coding-standards.md)
and document public functions and classes with Google-style docstrings.

## Check the build

```bash
uv run python infra/check_docs_source_links.py
uv run mkdocs build --strict
```

The link checker verifies GitHub source paths against the checkout. MkDocs
checks site navigation and Markdown links and builds the HTML in `site/`.
See [Contributing to Marin](contributing.md) for the pull request workflow.

[config]: https://github.com/marin-community/marin/blob/main/mkdocs.yml
[workflow]: https://github.com/marin-community/marin/blob/main/.github/workflows/marin-docs.yaml
