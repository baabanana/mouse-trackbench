# mouse-trackbench

[中文](README.md)

Published long-term multi-animal tracking methods, run on 4 minutes of 19 visually identical, RFID-tagged black mice and
scored by one scorer against a human-confirmed identity gold standard.

- **Runs**: idtracker.ai v6, TRex, SLEAP, multi-animal DeepLabCut (with and without its transformer re-ID), SAM 2.1 and
  SAM 3.1 (not run: out of GPU memory); the tracking stages of TRex and SLEAP and three generic trackers (ByteTrack,
  BoT-SORT, OC-SORT) on the same detector boxes; and, as reference, our system (detector, tracker, RFID identity layer) with
  and without its RFID identities. Why these methods, and why not others: `docs/methods-comparison.md`.
- **One scorer for all**: `eval/` (frame-level identity accuracy on the gold trajectory with three identity-naming rules,
  continuity through contacts, coverage, block-bootstrap intervals).
- **One table**: `results/final_table.csv` / `.md` is the single source of every number.
- **One command** rescoring everything from the two data packages: `scripts/reproduce.sh` (the packages are not public; see
  below).

## Layout

    methods/<ID>/            one directory per run: run.sh (entry point), README.md (what, configuration, environment,
                             weights, compute, patches, outputs, provenance), config.json (non-default parameters),
                             env.txt (exact packages), weights.sha256
    methods/_shared/<tool>/  code shared by the runs of one tool
    data/                    prepare_inputs.sh: the inputs every run.sh reads, from the data package
    eval/                    score.py, retention.py, final_table.py, compare_rebuild.py
    scripts/                 reproduce.sh, make_data_release.py, make_results_release.py, verify_release.py, test.sh
    results/                 final_table.csv, final_table.md
    docs/                    methods-comparison.md (methods text), references.md/.bib (checked citations),
                             third-party.md (licenses, outbound network use), datacards/, release-check.md
    paper/figures/           reserved for the figure scripts

## Data and results

Only the code is public. The two packages below are **not public**; they are available on request: contact the authors
via the poster page, https://neuroalliance26.murinova.com. Behaviour data are open through a demo MCP server, no login needed: https://demo-api.murinova.com/trumouse/mcp
(a different recording, not the rec1 window scored here).

| Package | Content | License |
|---|---|---|
| `rec1-identity-gold-4min-v1` | the 4-minute window: 8 original video chunks, frame table, detector and tracker outputs, identity layer, RFID reads (card codes T01–T20); 304 questions with human answers, the per-frame gold trajectory, the scorer's eval kit | CC BY 4.0 |
| `trackbench-results-v1` | every run's output CSV, the scored directories, the final table | CC BY 4.0 |

Each package has `SHA256SUMS`, `MANIFEST.sha256`, `DATACARD.md` and a standard-library `verify_release.py`. The packaging
and verification scripts are in this repository (`scripts/make_data_release.py`, `scripts/make_results_release.py`,
`scripts/verify_release.py`); `docs/datacards/` describes each package.

## Reproduce the numbers

This needs the two packages above (on request). With them:

```bash
uv sync --frozen
scripts/reproduce.sh --data <rec1-identity-gold-4min-v1> --results <trackbench-results-v1>   # about 2 minutes
```

It verifies both packages, rescores the 13 runs from their stored outputs, rebuilds the final table and compares every
number with the results package and with `results/final_table.csv` (exit 0 only if all are identical).

## Rerun a method

```bash
data/prepare_inputs.sh <extracted data package> <work>/data
methods/<ID>/run.sh ...        # see methods/<ID>/README.md: container layout, GPU, environment setup
```

The methods ran on Linux with an RTX 3090 (24 GB) and a CUDA 12.4 driver. Deterministic runs (G01–G03, X03, M05, the
tracking of X02 and M03) reproduce their outputs byte for byte; idtracker.ai sets no random seed, so M01 reproduces the
procedure but not the bytes. Each README says how its run was checked.

## Tests

```bash
scripts/test.sh     # unit tests on synthetic data, script syntax, privacy check of the tracked files
```

## License

Code: AGPL-3.0-only (`LICENSE`); see `docs/third-party.md` for the reasons and every third-party license. Data and
results packages: CC BY 4.0 (not public; provided under this license on request). Cite this repository with `CITATION.cff` and the methods with
`docs/references.bib`.
