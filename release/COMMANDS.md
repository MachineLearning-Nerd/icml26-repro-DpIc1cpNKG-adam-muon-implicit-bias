# Reproduction command record

This record lists the substantive source, environment, orchestration,
verification, and packaging commands. It excludes read-only formatting
commands such as `sed`, `jq`, `wc`, `find`, and `git status`, and never records
credential values or generated run wrappers.

## Startup and source audit

```text
orx skill
orx skill orx-experiment-tree
orx skill orx-evidence
orx skill orx-git
orx skill orx-compute
orx projects --json
orx project view 9b4a7195-49f1-435f-a53d-da234fb77271
orx runs 9b4a7195-49f1-435f-a53d-da234fb77271
git branch -a
git rev-parse HEAD
git rev-parse origin/master
git status --short
df -h .
orx lit "The Implicit Bias of Adam and Muon on Smooth Homogeneous Neural Networks"
orx paper 2602.16340 --full
curl -A 'OpenResearch-Reproduction/1.0' -L https://ar5iv.labs.arxiv.org/html/2602.16340 -o /tmp/2602.16340v3-ar5iv.html
curl -A 'OpenResearch-Reproduction/1.0' -L https://arxiv.org/html/2602.16340v3 -o /tmp/2602.16340v3-arxiv.html
curl -A 'OpenResearch-Reproduction/1.0' -L https://export.arxiv.org/e-print/2602.16340v3 -o /tmp/2602.16340v3-source.tar
shasum -a 256 /tmp/2602.16340v3-ar5iv.html /tmp/2602.16340v3-arxiv.html /tmp/2602.16340v3-source.tar
hf auth whoami
hf spaces info DineshAI/DpIc1cpNKG --revision 04a010ccd9813fc12c5a8bea933d04c788f72417 --expand sha
hf download DineshAI/DpIc1cpNKG --repo-type space --revision 04a010ccd9813fc12c5a8bea933d04c788f72417 --local-dir <protected-snapshot-dir>
hf download ICML-2026-agent-repro/verdicts verdicts.json --repo-type dataset --local-dir <protected-verdict-dir>
```

The live verdict row was selected with the exact predicate
`space_id == "DineshAI/DpIc1cpNKG"`.

## Fixed environment and baseline

```text
uv lock
uv sync --frozen
uv run --frozen python -m py_compile repro/src/verify_ib.py
orx create-experiment 9b4a7195-49f1-435f-a53d-da234fb77271 --title 'Validated 5-of-12 judged baseline' --run-command 'uv run --frozen python repro/src/verify_ib.py'
orx exp run 42bcc697-f404-4998-9453-e6f614936d5c --backend local
orx exp wait 42bcc697-f404-4998-9453-e6f614936d5c --timeout 480
orx logs 81994ddb-9183-4d33-a17a-14125a7c69b0 --head --bytes 200000
```

## Experiment tree

```text
orx create-experiment 9b4a7195-49f1-435f-a53d-da234fb77271 --title 'Paper-scale MNIST harness, 3-seed feasibility' --parent 42bcc697-f404-4998-9453-e6f614936d5c
orx exp run 6e2e04d5-a97b-4fdc-92bc-f37a650e4565 --backend local
orx exp wait 6e2e04d5-a97b-4fdc-92bc-f37a650e4565 --timeout 480
orx logs 449c2e6f-be0d-4bee-b3e1-696a650cf5e8 --head --bytes 200000

orx create-experiment 9b4a7195-49f1-435f-a53d-da234fb77271 --title 'Nonlinear cubic network with independent KKT references' --parent 6e2e04d5-a97b-4fdc-92bc-f37a650e4565
orx exp run 74115614-3a7e-4469-bb87-221053edf9e4 --backend local
orx exp wait 74115614-3a7e-4469-bb87-221053edf9e4 --timeout 480
orx logs dbf01a5d-9f1a-4895-bd81-bba22b0432a8 --head --bytes 250000

orx create-experiment 9b4a7195-49f1-435f-a53d-da234fb77271 --title 'Log-domain asymptotic optimizer continuation' --parent 74115614-3a7e-4469-bb87-221053edf9e4
orx exp run 00e39a42-edd7-423e-ac85-65ac5cac3bfd --backend local
orx exp wait 00e39a42-edd7-423e-ac85-65ac5cac3bfd --timeout 480
orx logs 9584df95-f839-453d-a6fb-64f3fc33c034 --head --bytes 250000

orx create-experiment 9b4a7195-49f1-435f-a53d-da234fb77271 --title 'Cumulative release evidence package' --parent 00e39a42-edd7-423e-ac85-65ac5cac3bfd
```

Two failed feasibility precursors on the first child and one rejected
non-discriminative KKT dataset on the second child are preserved in `orx runs`;
they were not accepted as evidence.

## Report and release validation

```text
uv run --frozen python repro/src/render_evidence_figures.py
xmllint --noout reports/implicit-bias-reproduction/images/*.svg
rsvg-convert <figure.svg> -o <preview.png>
uvx marimo check --strict notebooks/implicit_bias_reproduction.py
gh repo view MachineLearning-Nerd/icml26-repro-DpIc1cpNKG-adam-muon-implicit-bias --json visibility,url,defaultBranchRef
jq empty <candidate-dir>/logbook.json
shasum -a 256 <each-allowlisted-candidate-path>
git ls-remote origin refs/heads/orx/cumulative-release-evidence-package
```

All formal experiment nodes used the same inherited command:

```text
uv run --frozen python repro/src/verify_ib.py
```
