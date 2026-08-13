# Published release gate

- Previous live judged score: `5/12`
- Judged Hugging Face revision: `04a010ccd9813fc12c5a8bea933d04c788f72417`
- Judge head: `04a010ccd9813fc12c5a8bea933d04c788f72417`
- Candidate target: existing Space `DineshAI/DpIc1cpNKG`
- Published Hugging Face revision:
  `23779315b16f0237884d86130960c2fa6e3f0957`
- Candidate directory:
  `/Users/dineshjinjala/Documents/AllCode/ICMLPapers/OpenSearch/files/icml26-repro-dpic1cpnkg-adam-muon-implicit-bias/project/candidate-hf-2026-07-23`
- Winning scientific branch after cleanup: `research/log-domain-optimizer`
- Winning scientific branch before cleanup: `orx/log-domain-asymptotic-optimizer-continuation`
- Winning scientific Git SHA before identity normalization: `bca7b383c83347c030dc5ed769ef88fa013f21da`
- Winning run: `9584df95-f839-453d-a6fb-64f3fc33c034`
- Fixed command: `uv run --frozen python repro/src/verify_ib.py`

## Validation

- Old file count: 17
- Candidate file count: 214
- Missing old paths: 0
- New paths: 197
- Changed old paths: 1 (`logbook.json`, required to make additive pages reachable)
- Exact text-only upload allowlist: 198 paths
- Every allowlisted MIME type is textual
- Candidate `logbook.json` parses and all 13 referenced page files exist
- All four SVG figures parse as XML and were raster-rendered for visual review
- Secret-pattern files: 0
- Marimo validation: `uvx marimo check --strict notebooks/implicit_bias_reproduction.py`

`OLD_FILESET.txt` is a strict path subset of `CANDIDATE_FILESET.txt`. All old
pages and evidence files are byte-identical. Only the navigation data file
`logbook.json` changes; it adds the new campaign subtree.

`UPLOAD_MANIFEST.sha256` hashes every path in `UPLOAD_ALLOWLIST.txt`. The
manifest itself is held outside the candidate upload set to avoid a
self-referential hash.

## Publication state

Published after explicit approval. The exact downloaded revision contains 214
files, all 198 uploaded hashes match the candidate, and all 17 judged paths
remain present. Status: `awaiting_judge`. The live judged score remains 5/12.
