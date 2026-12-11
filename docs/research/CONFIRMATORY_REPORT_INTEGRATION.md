# Frozen confirmatory analysis report

The integration entry point joins the frozen study record, byte-level artifact
verification, and paired-cluster statistical analysis:

```bash
python -m rid.benchmarks.confirmatory_report path/to/manifest.json --output report.json
```

## Required manifest contract

Schema version is `1`; status must be exactly `frozen`. The manifest must
contain resolved source commit/package/environment-lock identity, dataset
version/licence/terms and explicit provenance + untouched-identity attestations,
the target population and independent cluster definition, primary comparator
and metric, margins, alpha, bounds, missingness/stopping/multiplicity policy,
and SHA-256 records for the outcomes CSV, frozen preregistration artifact, and
environment lock. The environment-lock digest is checked against the source
identity field rather than merely echoed.
Artifact paths must be relative to and remain inside the manifest directory.
Any `TBD`, `TODO`, `pending`, or `unknown` required string is rejected.

The statistical layer supports only the two co-primary Bonferroni procedure
already implemented by `paired_cluster_analysis`. It does not silently choose
margins, bounds, a cluster definition, or missingness rules.

## Important claim boundary

The report verifies exact bytes for the manifest-linked artifacts and runs the
configured paired-cluster analysis. It does **not** authenticate the manifest
author, prove dataset rights, prove independent clusters, establish untouched
holdout status, inspect callback closures, enforce a query firewall, or certify
that the structural runner is correct. Dataset and custodian statements remain
caller attestations. A statistical `PASS` is therefore not a confirmatory
scientific finding or a release gate by itself.

Do not use a manifest to revive retired GOOD-PCBA/PCBA or otherwise unapproved
sources. Independent provenance/licence review and custodian sign-off remain
mandatory.
