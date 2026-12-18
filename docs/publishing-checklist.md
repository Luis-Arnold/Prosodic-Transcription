# Publishing checklist

Steps in order. Items marked **Luis** need your accounts or registrations.

## Before the runs

- [ ] **Luis**: register for IViE and build `ivie.csv` (see `notebooks/run_benchmark.ipynb`).
- [ ] **Luis**: run the notebook on Google Colab (free T4 GPU), first with `LIMIT = 20`, then `LIMIT = 0`.
- [ ] Hand-check the labeller on 50 items and record agreement for the paper.

## Paper

- [ ] Fill every `\tbd{}` in `paper/main.tex` from `experiments/results/`.
- [ ] Add and verify the remaining related-work references.
- [ ] Compile with XeLaTeX (the IPA symbols need a Unicode font such as Charis SIL).
- [ ] **Luis**: request an arXiv endorsement for cs.CL if the account has no earlier cs.CL paper.
- [ ] **Luis**: submit to arXiv (primary cs.CL, cross-list eess.AS), licence CC BY 4.0.

## GitHub release

- [ ] Add the arXiv link to the README, `CITATION.cff` (`preferred-citation`) and the release notes.
- [ ] Set `version = "0.1.0"` in `pyproject.toml` and `__init__.py`; move the changelog entries under `[0.1.0]`.
- [ ] **Luis**: enable the repository in Zenodo (GitHub integration) so the release receives a DOI.
- [ ] Tag `v0.1.0` and publish the release with `docs/release-notes-v0.1.0.md`.

## Article and announcement

- [ ] Fill the numbers in `docs/article-draft.md`.
- [ ] **Luis**: publish on Medium within two days of the arXiv listing; post to LinkedIn and Hacker News the same day.

## Interspeech 2027 (deadline 9 February 2027)

- [ ] Move the paper into the official Interspeech 2027 kit, anonymise it, and check the policy on prior arXiv versions.
