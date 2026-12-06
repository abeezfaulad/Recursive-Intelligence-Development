# RID experiment provenance and reproduction

RID distinguishes three different records:

1. **Preregistration freeze:** records the study protocol hash and full code revision before confirmatory test access. The final-test-unopened flag is an author attestation, not technical proof.
2. **Run provenance manifest:** records exact config/data file hashes, code revision, random seed, command string, Python/platform metadata, and key package versions.
3. **Experiment output:** stores metrics, logs, predictions where permitted, and failure records produced by the actual run.

These records serve different purposes and should be retained together. Capture the run manifest before execution; after the run, archive the output directory and logs alongside it, without overwriting the frozen manifest.

## Capture and verify

Install RID with the development or research extras, then run **rid-record-run capture** before the experiment and **rid-record-run verify** when reviewing archived inputs. The CLI uses exclusive file creation; do not overwrite a prior manifest. Use a new run directory for each run.

A manifest contains hashes and filenames, not dataset bytes. Keep the data in an approved location and preserve its licence and access restrictions. Never place credentials, tokens, or private data in the command string or configuration.

## Limits

A matching manifest establishes that the supplied files match the recorded hashes and that the declared code revision matches the expected revision. It does not establish:
- that the experiment was actually run with the recorded command;
- that the random seed controls every nondeterministic operation;
- that the machine, drivers, CUDA libraries, or BLAS implementation are identical;
- that data provenance or labels are correct;
- that the study protocol was followed;
- that results are scientifically valid.

For publication, archive the manifest, preregistration, code revision, environment lock/export, logs, outputs, and any deviations together.
