# Contributing to ILLIAD

Bug reports, questions, documentation improvements, and code contributions
are welcome. Use [GitHub Issues](https://github.com/lcpp-org/illiad/issues)
to report bugs, request enhancements, or seek support. Check existing issues
first. For bugs, include steps to reproduce, expected and actual behavior,
the ILLIAD version or commit, relevant environment details, and a small input
example or error log when possible. For larger changes, opening an issue
first can help agree on scope; an issue is not required for every small fix.

## Branches and release scope

- `main` is for stable releases. Base fixes intended for the current stable
  release on `main`.
- `release/2.0` is for development of the v2.0.0 JOSS release. Base changes
  intended for that release on `release/2.0`.
- Use short-lived feature or fix branches, such as `fix/particle-output` or
  `docs/example-inputs`, and target their base branch when opening a pull request.

Version 2.0 intentionally breaks v1.x interfaces to provide a clean foundation;
maintaining legacy v1.x compatibility is not a requirement for v2 contributions.
The existing [public API documentation](docs/PUBLIC_API.md) describes v1.1 and its
1.x compatibility policy, which still applies to fixes for that series.

The [v2.0 I/O specification](docs/IO_ARCHITECTURE.md) defines the planned
directory hierarchy, nested configurations, inheritance and manifests.
The initial JOSS release will exclude experimental extensions and the NVIDIA
Warp backend.
Existing release documentation describes the current tree, not the planned
v2.0 scope; discuss scope questions in an issue before extending these areas.

## Making a pull request

1. Fork the repository if you do not have write access, clone your fork, and
   create a feature or fix branch from the appropriate base above. Follow the
   [README installation instructions](README.md#requirements-and-installation)
   to set up a development environment when needed.
2. Keep changes focused on one problem. Update relevant documentation and
   examples when behavior, configuration, or input/output interfaces change.
3. Run checks relevant to the change and record the commands and results.
   Small reproducible examples and manual checks are useful; explain missing
   data, hardware, or other limits that prevented verification. For
   documentation changes, check links and run `git diff --check`.
4. Push your branch to GitHub and open a pull request against the chosen base.
   Use the template to explain the change, link any related issue, and report
   verification. Draft pull requests are welcome for early feedback.

## Running the tests

Follow the [README installation procedure](README.md#requirements-and-installation)
with Python 3.13, the CPU PyTorch build, and the `test` extra to match CI.
For development directly from the checkout, you can install the test extra
in editable mode with `python -m pip install -e ".[test]"`. Use the ordinary
installation when checking the installed package as CI does.

Run the tests from outside the checkout with the virtual environment active.

```bash
source_checkout="$PWD"
cd "$(mktemp -d)"
MPLBACKEND=Agg python -I -m pytest --import-mode=importlib "$source_checkout/tests"
```

Put each tested capability in a `tests/test_<topic>.py` module and name test
functions `test_*`. Use small synthetic inputs, local fixtures for repeated
setup and explicit tolerances with units or a discretization rationale.
The initial suite covers installed imports, CLI help and a circular current
loop. Add modules as verification cases become available for field generation
and interpolation, field lines and Poincaré analysis, flux and gradients, Boris
integration, collisions, configuration and manifests, and end-to-end workflows.

## Scientific changes

Describe the units, coordinate conventions, assumptions, and expected
numerical effects of scientific code changes. Validate against an analytical
case, trusted reference, or previous result where appropriate, explaining
tolerances and intentional differences. Add a focused regression test when
practical, especially for numerical bug fixes. Report relevant solver settings,
random seeds, and CPU/GPU environment so others can reproduce the check;
CPU-only checks do not establish GPU behavior.

Keep large generated data and run outputs out of pull requests. Provide small
reproducible inputs or describe how to obtain the required data, consistent
with the [data policy](docs/RELEASE_CONTENTS.md#data-policy).

## Review and merge

A maintainer reviews the scope, clarity, scientific reasoning, and reported
verification, and may ask for revisions or additional evidence. Once concerns
are resolved, a maintainer merges the pull request into the appropriate branch.
The release branch is integrated into `main` when the release is ready.
There is no prescribed number of reviewers or required merge style in this
workflow. Automated CI checks and branch protection are not prerequisites
established by this guide; include your verification results in the pull request.
