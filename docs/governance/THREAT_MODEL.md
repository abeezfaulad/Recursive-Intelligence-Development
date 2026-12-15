# RID threat model and security boundaries

**Status:** engineering threat model; not an external security assessment.

## Scope and intended use

RID is research software for evaluating candidate changes to structured state.
It is not an unrestricted autonomous agent, a distributed database, or a
security-certified production system. The core pipeline does not execute
candidate payloads. The five module APIs are research components whose safety
depends on their callers, evaluation data, deployment environment, and human
governance.

## Assets

- Integrity and recoverability of versioned knowledge state.
- Provenance and review status of hypotheses and candidate proposals.
- Confidentiality of user-provided data, task labels, and experiment artifacts.
- Correct separation of support, discovery, validation, retention, and final
  query data.
- Availability of the process, database, and experiment runners.
- Integrity of package releases and dependency supply chain.

## Trust boundaries

1. **Proposal boundary:** candidate descriptions and payloads are untrusted data.
   RID stores metadata and never evaluates payload strings as Python, SQL, shell,
   or model code.
2. **Evidence boundary:** evidence references and imported documents are
   identifiers or untrusted content, not executable instructions. A future
   LLM-backed evidence reader must add prompt-injection controls and source
   isolation before deployment.
3. **Evaluation boundary:** evaluator callbacks are trusted application code.
   RID cannot prove that their samples are independent, unbiased, correctly
   measured, or free of query-label leakage.
4. **Persistence boundary:** PostgreSQL databases and backups may be corrupted or
   modified outside RID. SHA-256 checksums detect accidental changes but do
   not authenticate data against an attacker who can rewrite both data and
   checksums.
5. **Release boundary:** PyPI artifacts and GitHub workflows are part of the
   software supply chain. Trusted Publishing reduces long-lived-token exposure
   but does not replace dependency review or protected release approvals.

## Threats and current mitigations

| Threat | Current mitigation | Remaining gap |
|---|---|---|
| Candidate payload attempts code execution | Payload is treated as inert metadata; no eval, exec, or shell dispatch in the core commit path | Review every future plugin/adapter before adding execution |
| Caller bypasses research review | RIDPipeline requires explicit SDPE review and discovery/validation; SDPE returns defensive copies | RIDFramework exposes an exploratory one-stage API; caller identity and authorization are external |
| Evidence prompt injection | Core registry stores references only and does not parse evidence as instructions | Any future LLM evidence consumer needs a separate threat model |
| PostgreSQL accidental corruption | Per-version SHA-256 checksums, integrity verification, transactional apply/rollback; durability depends on PostgreSQL server fsync/synchronous_commit and replication settings | Checksums are not signatures or tamper-proof authentication |
| Oversized state causes resource exhaustion | PostgreSQL store defaults to a 64 MiB serialized-state limit per version; callers may explicitly configure or disable it | No global CPU, graph-size, memory, or request-rate quotas |
| Invalid JSON values or keys | Non-finite values and non-string mapping keys are rejected | Other semantic validation remains application-specific |
| Backup overwrites live database | Backup destination must differ from the live database path | Backup encryption, access control, retention, and restore drills remain deployment duties |
| Dataset split leakage | Preflight validates scaffold-group disjointness and writes discovery/validation indices; model loader excludes official OOD test file | Protocol cannot prove no prior label access or all forms of source leakage |
| Dependency or release compromise | CI, package metadata checks, isolated wheel install, PyPI Trusted Publishing | No SBOM policy, signing/attestation review, dependency pinning audit, or external supply-chain assessment yet |
| Malicious or malformed model/data input | Some schema and finite-value checks exist in adapters | Dataset parsers and training loops need per-source limits and adversarial-input testing |

## Required deployment controls

Before production or multi-user deployment, add and test:
- authenticated user and service identities with least-privilege database access;
- filesystem permissions and encrypted, access-controlled backups;
- bounded request sizes, graph counts, feature dimensions, training time,
  memory, worker counts, and timeouts;
- dependency lock/upgrade policy, vulnerability scanning, and SBOM generation;
- backup restore drills, disk-full and I/O-failure tests, and multi-process
  contention tests;
- monitoring, audit-log retention, shutdown and recovery procedures;
- external security review and a documented incident-response process.

## Security claims policy

Passing tests means only that the tested cases passed. The PostgreSQL adapter is
transactional persistence with integrity checks, not a cryptographic tamper-proof ledger or consensus service.
Human-review flags are workflow gates, not authentication. The architecture
and this document do not certify RID as safe, secure, private, or production
ready.


## Sequential validation ledger boundary

The optional sequential commit API persists round allocation, candidate and
evaluator digests, validation-source IDs, a predeclared sampling-unit manifest,
and commit status in the PostgreSQL knowledge store. It consumes the source
and all declared unit IDs before the validation callback is opened, and
recomputes the sequential decision from raw observations at commit. This does
not make untrusted evaluator callbacks safe: the caller-supplied digest is
frozen as an identity assertion but is not calculated from or authenticated
against callback code, and identifiers do not establish sample independence
or prevent holdout leakage outside the store. The PostgreSQL ledger
is not a multi-host distributed transaction service. Treat the statistical
guarantee as conditional on the declared sampling design and evaluator
provenance. See
[durable sequential validation protocol](../mathematics/DURABLE_SEQUENTIAL_VALIDATION_PROTOCOL.md).
