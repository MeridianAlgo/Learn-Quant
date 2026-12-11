# Contributing to Learn-Quant

Thanks for helping. Learn-Quant is a set of small, self-contained lessons, and
most contributions are one of three things: a new lesson, a fix to an existing
one, or a better explanation.

## Before you start

* **Questions and ideas** belong in
  [Discussions](https://github.com/MeridianAlgo/Learn-Quant/discussions).
  For a new lesson, check the open
  [lesson requests](https://github.com/MeridianAlgo/Learn-Quant/issues?q=is%3Aissue+is%3Aopen+label%3Alesson-request)
  first, then open one so nobody duplicates the work.
* **Bugs and wrong formulas** go in an
  [issue](https://github.com/MeridianAlgo/Learn-Quant/issues/new/choose).
  Wrong maths is the most valuable bug report we get.
* **Security problems** should be reported privately, see [SECURITY.md](SECURITY.md).

## Setting up

```bash
git clone https://github.com/MeridianAlgo/Learn-Quant
cd Learn-Quant
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt -r requirements-dev.txt
```

Python 3.10 or later. JavaScript lessons need Node.js 18 or later and have no
dependencies.

## What a lesson looks like

Each lesson is one folder at the top level, named `Track - Topic`, for example
`Quantitative Methods - Fractional Differentiation`. Inside it:

1. **`README.md`** explains the idea, gives the formulas, shows a short usage
   example, lists the caveats under "Things to watch", and links to related
   lessons under "Where to go next". This file becomes the page on the
   [docs site](https://meridianalgo.github.io/Learn-Quant/).
2. **One focused source file** (`snake_case.py` or `camelCase.js`) with a
   module docstring, small functions with docstrings, and a runnable demo
   under `if __name__ == "__main__":`.
3. **A test file** in `z_tests/` named `test_<topic>.py` (or
   `test_<topic>_js.js`). Tests import the lesson by adding its folder to
   `sys.path`, see any existing test for the pattern.

Keep lessons self-contained: a lesson must not import from another lesson.
NumPy, pandas and SciPy are fine. Anything else needs a good reason and an
entry in `requirements.txt`.

## House style

* Explain why before how. The reader should understand what problem the
  method solves before seeing the code.
* Write out the algorithm by hand where it teaches something, even if a
  library would do it in one line. Say so in the README when you do.
* Plain sentences. British spelling is used throughout the existing lessons
  (optimise, normalise), please keep to it.
* Test against known values (textbook examples, closed forms, put call
  parity) rather than only checking that code runs.
* No live network calls in tests.

## Before opening a pull request

```bash
ruff check .
ruff format .
pytest z_tests -q
for f in z_tests/*_js.js; do node "$f"; done
python docs_builder.py          # regenerates z_docs/ and mkdocs.yml
mkdocs build --strict           # optional, needs mkdocs-material
```

Commit the regenerated `z_docs/` and `mkdocs.yml` along with your lesson.
If you add a lesson, also add a row for it in the module directory in
`README.md`.

CI runs the linter, the Python suite on 3.10 to 3.13, the JavaScript suites,
CodeQL, and a strict docs build. All of them need to pass.

## Commit messages

We use short [Conventional Commit](https://www.conventionalcommits.org/)
prefixes: `feat:` for new lessons, `fix:` for corrections, `docs:` for
explanations, `test:`, `ci:` and `chore:` for the rest.

## Code of conduct

Everyone taking part is expected to follow the
[Code of Conduct](CODE_OF_CONDUCT.md).

By contributing you agree that your contribution is licensed under the
[MIT License](LICENSE).
