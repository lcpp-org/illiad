# Contributing to ILLIAD

Bug reports, questions, documentation improvements, and code contributions
are welcome. Use [GitHub Issues](https://github.com/lcpp-org/illiad/issues)
to report bugs, request enhancements, or seek support. Check existing issues
first. For bugs, include steps to reproduce, expected and actual behavior,
the ILLIAD version or commit, relevant environment details, and a small input
example or error log when possible.

Before making a substantive change, open an issue or reference an existing
one. Discuss the scope of significant changes there before starting work.
Minor corrections such as typos can skip the issue.

## Branches and release scope

`main` is the primary development branch and integrates the Warp implementation.
Create a short-lived branch from the latest `main`. Common names include
`feature/particle-source`, `fix/particle-output`, `docs/example-inputs`,
`test/gyro-orbit`, `refactor/plotting`, and `experiment/field-interpolation`.
These are conventions, not requirements.

Version 2.0 intentionally breaks v1.x interfaces. The
[public API documentation](docs/PUBLIC_API.md) describes v2 and retains the
1.x compatibility policy for fixes to that series. See the
[v2.0 I/O specification](docs/IO_ARCHITECTURE.md) for nested configurations,
stage directories, and manifests.

## Making a pull request

1. If you lack write access, fork the repository, clone your fork, and create
   your branch from the upstream repository's latest `main`. Follow the
   [README installation instructions](README.md#requirements-and-installation)
   to set up a development environment when needed.
2. Keep changes focused on one problem. Update relevant documentation and
   examples when behavior, configuration, or input/output interfaces change.
3. Run checks relevant to the change and record the commands and results.
   Small reproducible examples and manual checks are useful; explain missing
   data, hardware, or other limits that prevented verification. For
   documentation changes, check links and run `git diff --check`.
4. Push your branch to your fork or the shared repository and open a pull
   request against `main` in `lcpp-org/illiad`. Use the template to explain the
   change and report verification. Draft pull requests are welcome for early
   feedback.

Several pull requests can address one issue. Use `Refs #123` while work
remains and `Closes #123` in the pull request that fully resolves it. For a
minor correction without an issue, write "None".

Labels categorize issues and pull requests, sub-issues break larger tasks
into smaller ones, and milestones group work by intended release.

## Running the tests

Follow the [README installation procedure](README.md#requirements-and-installation)
using Python 3.11 or newer. The standard installation includes Warp. For
development, use `python -m pip install -e ".[test]"`
and run `python -m pytest` from the repository root.

CPU CI tests the installed package on Linux and Windows with Python 3.11
and 3.14. To reproduce its checks in Bash, start at the repository root
with a fresh virtual environment active. The subshell runs pytest outside
the checkout.

```bash
python -m pip install ".[test]"
python -m pip check
(
  source_checkout="$PWD"
  test_dir="$(mktemp -d)" || exit 1
  cd "$test_dir" || exit 1
  CUDA_VISIBLE_DEVICES="-1" MPLBACKEND=Agg python -I -m pytest "$source_checkout/tests"
)
```

Put each tested capability in a `tests/test_<topic>.py` module and name test
functions `test_*`. Use small synthetic inputs, local fixtures for repeated
setup and explicit tolerances with units or a discretization rationale.

The suite checks package imports, CLI behavior, configuration, stage paths,
manifests, and plotting. Numerical cases include a circular current loop,
magnetic field interpolation, Poincaré crossings, flux reconstruction,
Boris orbits, collisions, and particle plane crossings. Workflow tests exercise
field generation, Poincaré tracing, flux profiles, and ion transport.

## Scientific changes

Describe the units, coordinate conventions, physical assumptions, and expected
numerical effects of scientific code changes. Validate against an analytical
case, trusted reference, or previous result where appropriate, explaining
tolerances and intentional differences. Add a focused regression test when
practical, especially for numerical bug fixes. Report relevant solver settings,
random seeds, and CPU/GPU environment so others can reproduce the check.
CPU-only checks do not establish GPU behavior.

Keep large generated data and run outputs out of pull requests. Provide small
reproducible inputs or describe how to obtain the required data, consistent
with the [data policy](docs/RELEASE_CONTENTS.md#data-policy).

## Review and merge

Changes to protected branches normally go through pull requests. The
maintainer evaluates the scope, clarity, scientific reasoning, and reported
verification and may request revisions or additional evidence. Independent
approval is optional. All required CI checks must pass before merging.

The maintainer squash-merges each pull request into a single commit.
GitHub automatically deletes eligible working branches after merge.

## Releases and versioning

Merging into `main` does not create a release. Each release identifies a
tagged commit and has release notes. ILLIAD follows Semantic Versioning
(`MAJOR.MINOR.PATCH`) for its public API. Increment the major version for
incompatible changes, minor for backward-compatible features, and patch for
backward-compatible fixes. Prereleases may be alphas, betas, or release
candidates.

Explicitly document changes affecting scientific results, numerical methods,
configuration compatibility, or output formats in the pull request and
release notes.
