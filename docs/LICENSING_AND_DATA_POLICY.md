# RID software licensing and third-party data policy

**Scope:** RID/RIDPy software distribution and research datasets.
**Policy status:** operational restriction; not a legal opinion.

## 1. RID software license

RID's original software is distributed under the Apache License, Version 2.0
(Apache-2.0).

The authoritative repository-level indicators must remain aligned:

- Root `LICENSE`: full Apache License 2.0 text.
- `pyproject.toml`: `license = "Apache-2.0"` and `license-files = ["LICENSE"]`.
- `CITATION.cff`: `license: Apache-2.0`.
- README and package documentation: describe the RID software license as Apache-2.0.

Do not change the distribution's license to GPL merely because a separately
licensed dataset or tool is used in research. Conversely, the Apache license
for RID code does not relicense third-party material.

## 2. GOOD benchmark: code and dataset are distinct

The GOOD project README states that GOOD datasets are MIT-licensed and GOOD
code is GPL-3.0-licensed. These are separate claims about separate materials.
RID's GOOD-PCBA adapter must remain independently implemented: do not copy,
vendor, import, or incorporate GOOD's GPL-licensed loader implementation into
the Apache-licensed RID runtime.

The linked dataset licence is `LICENSE.txt` on Google Drive (file ID
`1xA-5q3YHXLGLz7xV2tT69a9dcVmiJmiV`). The link currently resolves to a
Google sign-in page in the available review environment, so the actual licence
text has not been independently inspected. The README statement is recorded
as the project's published assertion, not as verified licence text or a legal
clearance of every record inside GOOD-PCBA.

## 3. GOOD-PCBA and PubChem provenance boundary

GOOD-PCBA is derived from MoleculeNet PCBA and PubChem BioAssay records.
PubChem identifies source-specific contributor terms and directs users to
check the relevant contributing source. Therefore the GOOD project's general
MIT dataset statement alone is not treated by this repository as sufficient
clearance for every upstream assay record, tested substance, or downstream
redistribution.

The repository has an exact inventory of 128 PubChem assay identifiers, but
that inventory is not equivalent to 128 completed source/licence checks.
Record-level PubChem pages independently reviewed for AIDs 1030, 1452,
485281, 504327, and 624170 identify NCATS (legacy source ID NCGC) as the assay
submitter. The NCATS PubChem source profile identifies the organization but
does not expose an explicit licence statement. These five checks do not prove
that the other 123 AIDs have the same submitter, nor do they establish the
terms for any of the tested-substance records (SIDs) or their chemical
structures.

AIDs 1452 and 504327 also display ChEMBL as an additional information source
with a CC BY-SA 3.0 notice for ChEMBL data. That is an ancillary provenance
signal, not evidence that ChEMBL data is included in the GOOD-PCBA payload; do
not copy ChEMBL annotations into RID without separately observing their
attribution and share-alike requirements.

**Final project disposition (2026-12-09): GOOD-PCBA is retired from RID's
active research and release-validation pipeline.** The project will not seek
permissions or rely on obtaining them. No GOOD-PCBA assay, SID, structure,
extracted graph, or dataset-derived tensor is approved for further experiments,
redistribution, or publication by RID. This is a conservative project decision,
not a legal finding that all use is prohibited.

Primary records to consult:

- GOOD project: https://github.com/divelab/GOOD
- GOOD-PCBA dataset implementation documentation:
  https://good.readthedocs.io/en/latest/_modules/GOOD/data/good_datasets/good_pcba.html
- Pinned GOOD mirror snapshot:
  https://huggingface.co/datasets/citrinegui/GOOD/tree/29cf40c24604cefaf95f9bd8eb055608ad09da86
- PubChem download and contributor licensing guidance:
  https://pubchem.ncbi.nlm.nih.gov/docs/downloads
- PubChem data-source provenance:
  https://pubchem.ncbi.nlm.nih.gov/docs/data-sources

The detailed preliminary audit and AID inventory are tracked in
[the GOOD-PCBA licensing audit PR](https://github.com/abeezfaulad/Recursive-Intelligence-Development/pull/67).
That audit remains preliminary.

## 4. Retirement and operational restrictions

GOOD-PCBA is no longer an active RID benchmark. The previous technical
preflight and CPU smoke remain historical engineering checks only; they are
not scientific validation and must not be used as evidence for RID performance,
OOD generalization, or release readiness. All GOOD-PCBA and OGB adapter modules,
the OGB workflow, dataset-specific tests, and the obsolete smoke-trigger file
have now been removed from the active source and test trees. Their old source
remains recoverable from repository history, but is not importable from the V2
package tree and must not be restored without a new data-rights decision.

Effective immediately:

1. Do not bundle GOOD-PCBA archives in RIDPy wheels or source distributions.
2. Do not commit the archive, extracted graph records, or dataset-derived
   tensors to the repository.
3. Do not upload those materials as public CI artifacts or publish a mirror.
4. Do not run new experiments, train models, tune methods, or report new
   results using GOOD-PCBA in RID.
5. Quarantine any retained local archive, extracted records, structures,
   tensors, and derived artifacts; restrict access and do not sync, upload,
   share, or publish them. Arrange deletion of retained data copies under the
   project's data-retention process. Preserve only non-data audit metadata
   (such as identifiers, checksums, retrieval notes, and this decision).
6. Do not redistribute dataset-derived artifacts or include them in releases,
   packages, repository commits, or public CI artifacts.
7. Keep historical smoke-test metrics clearly labelled as non-confirmatory
   engineering diagnostics; do not use them as model-performance evidence.
8. If the benchmark is ever reconsidered, treat that as a new approval decision
   requiring independently verified terms and provenance before any use.

These are conservative project controls. They do not assert that every form of
local use is legally permitted, nor do they substitute for legal advice.

## 5. Reconsideration is out of scope

No permission request or clearance work is planned. Reconsidering GOOD-PCBA
would require a new explicit project decision and a fresh legal/provenance
review before any data access or experiments. The current release path must
not depend on GOOD-PCBA.

- the exact linked GOOD dataset-license text and its version/source;
- a source/depositor and licence/terms disposition for each of the 128 AIDs;
- written confirmation from GOOD maintainers, NCATS, and any other relevant
  rights holders covering the intended uses;
- provenance and applicable terms for molecular structures/tested substances;
- required attribution and citation text;
- a record of unresolved/ambiguous sources and the decision for each;
- independent review of any intended redistribution or publication artifact.

A public AID, downloadable record, checksum, or dataset-card label is not by
itself evidence of redistribution permission.

## 6. Release checklist

Before each RIDPy release:

- Confirm `pyproject.toml`, `CITATION.cff`, README, and root `LICENSE`
  consistently identify Apache-2.0 for RID's own software.
- Inspect the built wheel and source distribution contents.
- Confirm no dataset archive, extracted dataset, graph tensor, or local
  experiment output is packaged.
- Confirm third-party notices and dependency licences are reviewed separately.
- Keep dataset clearance separate from software package release readiness.

**Current decision:** RIDPy software remains Apache-2.0. GOOD-PCBA is
**retired from active RID research and release validation**. Retained copies
and derived data are quarantined pending deletion; no GOOD-PCBA data or
derived artifact may be used in new RID experiments, redistributed, or
packaged. No dataset is included in RIDPy.


## 6. OGB MolHIV data-use boundary

The OGB repository/software licence and the terms applicable to underlying
MoleculeNet/PCBA records are separate questions. The repository has not
completed an independent source-specific rights review for the OGB MolHIV
data path. OGB documentation and a public download endpoint are not treated as
proof that every upstream record is cleared for RID's intended use.

**Project disposition (2026-12-09): OGB MolHIV real-data experiments are
disabled in the RIDPy V2 candidate.** No OGB dataset download, training run,
or data artifact upload is performed by the V2 CI or package workflow. The
OGB optional package extra and console entry point are omitted from the V2
candidate. Historical smoke artifacts are not confirmatory evidence and must
not be reused as scientific results. Reconsideration requires a new explicit
project decision, independent source-specific rights review, and a frozen
S1 preregistration before any data access. No permission request or clearance
work is planned.

This is an operational restriction, not a legal conclusion that all OGB data
use is prohibited.
