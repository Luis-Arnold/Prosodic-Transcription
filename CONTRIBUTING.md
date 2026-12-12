# Contributing

Contributions to the code, tests, documentation and notation specification are made through GitHub issues and pull requests.

## Development setup

The project requires Python 3.10 or later and uses `uv` to manage its environment and dependencies. Clone the repository and install the dependencies before making changes.

```sh
git clone https://github.com/Luis-Arnold/Prosodic-Transcription.git
cd Prosodic-Transcription
uv sync
```

## Checks

Continuous integration runs three checks on every push to `main` and every pull request. Run all three locally before opening a pull request.

```sh
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

The first command checks for lint errors, the second verifies code formatting, and the third runs the test suite.

## Pull requests

Keep each pull request focused on one topic so that it can be reviewed and merged independently. Link any relevant issue and explain how the change was checked.

## Audio in tests

Tests must generate any audio they need in code rather than relying on checked-in recordings. Never commit audio recordings to the repository without clear redistribution rights.

## Specification changes

Changes to the notation specification follow a two-step process:

1. Open a "Specification proposal" issue using the repository issue form and discuss the proposal there.
2. Once the proposal has been discussed, open a pull request that implements the change and links to that issue.
