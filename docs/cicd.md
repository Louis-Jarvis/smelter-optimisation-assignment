# CI, documentation and package releases

This guide is for contributors who want to understand what happens after a change
is proposed, and maintainers setting up the repository's publishing credentials.
The workflow definitions in `.github/workflows/` are the source of truth.

## From a change to published documentation

Continuous integration (CI) checks a change automatically. Continuous delivery
here means deploying the documentation after checks pass; publishing the Python
package is a separate, **manual** action.

```mermaid
flowchart LR
    PR[Open or update a pull request] --> CI[Run checks on Python 3.10 and 3.11]
    Push[Push to main] --> CI
    CI -->|Successful push to main| Pages[Build and deploy GitHub Pages]
    Manual[Manually run Release on main] --> Checks[Run the same checks]
    Checks -->|Pass| Release[Prepare a package release]
```

The `ci-cd.yml` workflow runs for pull requests, pushes to `main`, and when
called by another workflow. It installs the project with Poetry, runs pytest and
the headless example, builds the documentation in strict mode, and runs Ruff
linting. The Ruff formatting check reports differences but does not fail the
workflow. A successful **push to `main`** also deploys the MkDocs site to the
`gh-pages` branch; a pull request or manually called workflow does not deploy it.

To reproduce the core checks locally, install the project with `poetry install`,
then run:

```bash
poetry run pytest -v
poetry run python main.py
poetry run mkdocs build --strict
poetry run ruff check --target-version=py39
poetry run ruff format --diff --target-version=py39
```

For a live documentation preview, run `make docs`. The `poetry.lock` file
records dependency versions; it is separate from the package's own version.

## How package versions are chosen

`pyproject.toml` holds the package name and its Poetry version. See the current
version without changing it with:

```bash
poetry version
```

The release workflow uses Python Semantic Release and the commit history to
choose a version. With the usual Conventional Commits rules, a `fix:` suggests a
patch release, a `feat:` suggests a minor release, and a breaking change can
suggest a major release. The actual result depends on the commits and the
release tool's configuration. Write clear commit and merge messages, and check
the release logs when the version matters.

For example, starting at `1.2.0`, a patch would be `1.2.1`, a minor release
`1.3.0`, and a major release `2.0.0`. These are examples, not instructions to
set the version manually. Poetry can change the version with commands such as
`poetry version patch`, but that is **not** a required step in this repository's
automated release process. Avoid manually bumping the version or creating a tag
as an extra step in a normal automated release.

The release configuration points Semantic Release at the version in
`pyproject.toml` and configures a changelog and `poetry build`. It is intended to
create a version commit, tag and GitHub release, and build a wheel and source
archive. The action installs its own release tool, so the development dependency
in `pyproject.toml` does not pin the version used by the action. Check the run
logs and resulting files rather than assuming every configured step succeeded.

## How a package reaches PyPI

```mermaid
flowchart TD
    Start[Maintainer runs Release on main] --> CI[CI checks pass]
    CI --> Version[Semantic Release chooses version and builds distributions]
    Version --> Test[Poetry uploads distributions to TestPyPI]
    Test --> Verify[Download wheel, compare bytes and install it]
    Verify --> PyPI[Upload distributions to PyPI]
    PyPI --> Assets[Attach distributions to GitHub Release]
    Version -->|No release needed| Done[Publishing steps are skipped]
```

The same files in `dist/` are intended for both registries. The TestPyPI check
compares the downloaded wheel with the local wheel and installs it; it does not
run the solver or test dependency installation from TestPyPI. A failure stops
later steps. GitHub Pages deployment is independent of package publication.

### Known release blocker

The currently pinned
[`python-semantic-release` v8.3.0 action](https://raw.githubusercontent.com/python-semantic-release/python-semantic-release/v8.3.0/action.yml)
maps its `version` output to its `released` output. This repository passes that
value to the TestPyPI verification step as the package version. If `released` is
`true`, the check asks for `smelter_optimisation==true`, so it cannot verify the
intended wheel and the workflow will stop before publishing to PyPI. The action
also installs the release tool without a version pin. Fix and validate the release
workflow before relying on it to publish; this guide does not change the workflow.

A failed run is not necessarily rolled back: a version commit, tag, GitHub
release, or TestPyPI upload may already exist. Inspect the run, repository history
and both registries before retrying. A rerun may decide there is no new release
and skip publication; reconcile the existing release and registry state first.

## Set up publishing for a repository

A repository administrator and package owners need to complete these steps.
TestPyPI and PyPI are separate services with separate accounts and tokens.

1. Enable GitHub Actions for the repository. The workflows request write access to
   repository contents where needed. Check organisation policies and branch
   protection rules allow the release action to create its commit and tag, and
   the documentation action to update `gh-pages`.
2. Under **Settings → Pages**, configure **Deploy from a branch**, selecting
   `gh-pages` and `/ (root)`. The workflow creates or updates that branch after a
   successful push to `main`. See [GitHub's Pages setup guide](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site).
3. Create accounts on [TestPyPI](https://test.pypi.org/) and [PyPI](https://pypi.org/),
   and ensure the publishing accounts have rights to the project name. Follow
   the [Python Packaging guide to TestPyPI](https://packaging.python.org/en/latest/guides/using-testpypi/)
   for a new test project. Use project-scoped API tokens where the project
   already exists; a new project may need an account-scoped token for its first
   upload. See [PyPI's API token guidance](https://pypi.org/help/#apitoken).
4. In **Settings → Secrets and variables → Actions**, add these **repository
   secrets** using the corresponding token values:

   | Secret | Used for |
   | --- | --- |
   | `TEST_PYPI_API_TOKEN` | Poetry upload to TestPyPI |
   | `PYPI_API_TOKEN` | PyPI publishing action |

   Keep tokens private and rotate them if exposed. `GITHUB_TOKEN` is supplied by
   GitHub Actions automatically; do not create a personal token under that
   name. These workflows do not specify a GitHub environment, so environment-only
   secrets are not sufficient. See [GitHub's secrets documentation](https://docs.github.com/en/actions/security-for-github-actions/security-guides/using-secrets-in-github-actions).
5. After the known blocker is fixed and validated, open **Actions → Release →
   Run workflow**, select `main`, and run it. Only the `main` branch is eligible.
   Check the run's logs, the GitHub release, TestPyPI and PyPI before announcing a
   release. The workflow currently uses API tokens for both registries; it does
   not configure PyPI Trusted Publishing.

The release is manual and guarded by a concurrency group so two package release
runs do not publish at the same time. Merely merging a pull request does not
publish a package.
