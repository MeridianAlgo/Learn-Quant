## What this changes

<!-- One or two sentences. Link the issue or discussion if there is one: "Closes #123". -->

## Type of change

- [ ] New lesson
- [ ] Fix to an existing lesson (code or maths)
- [ ] Explanation or docs improvement
- [ ] Tests only
- [ ] CI, tooling or repository housekeeping

## Checklist

- [ ] `ruff check .` and `ruff format --check .` pass
- [ ] `pytest z_tests -q` passes, and new code has tests against known values
- [ ] JavaScript changes: the matching `node z_tests/test_*_js.js` passes
- [ ] `python docs_builder.py` was run and the regenerated `z_docs/` and `mkdocs.yml` are committed
- [ ] New lessons: folder has `README.md`, one source file with a `__main__` demo, a row in the README module directory
- [ ] The lesson does not import from another lesson and makes no network calls in tests

## Notes for the reviewer

<!-- Anything non-obvious: a formula source, a numerical choice, a known limitation. -->
