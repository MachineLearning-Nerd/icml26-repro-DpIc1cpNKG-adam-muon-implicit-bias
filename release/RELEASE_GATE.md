# Candidate release gate

- Previous live judged score: `5/12`
- Judged Hugging Face revision: `04a010ccd9813fc12c5a8bea933d04c788f72417`
- Judge head: `04a010ccd9813fc12c5a8bea933d04c788f72417`
- Candidate target: existing Space `DineshAI/DpIc1cpNKG`
- Candidate directory:
  `/Users/dineshjinjala/Documents/AllCode/ICMLPapers/OpenSearch/files/icml26-repro-dpic1cpnkg-adam-muon-implicit-bias/project/candidate-hf-2026-07-23`
- Winning scientific branch: `orx/log-domain-asymptotic-optimizer-continuation`
- Winning scientific Git SHA: `bca7b383c83347c030dc5ed769ef88fa013f21da`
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

Not published. Publication requires one explicit user approval after the
claim-by-claim forecast is presented. After approval, upload only the exact
allowlist to `DineshAI/DpIc1cpNKG`, verify the returned Space revision, mark
the paper awaiting judge, and mirror the exact text paths to `master`.
