# Security policy

RID is an experimental research framework. Do not use it as a safety-critical or production autonomous system.

## Reporting a vulnerability

Please do not disclose suspected vulnerabilities in public issues or pull requests.

Use GitHub's **Report a vulnerability** / private vulnerability reporting option on this repository's Security tab when it is available. If private reporting is unavailable, contact the repository maintainer through their GitHub profile and request a private reporting channel before sending technical details.

Include:
- affected version, commit, or package;
- impact and realistic attack conditions;
- minimal reproduction steps or a proof of concept;
- any suggested mitigation.

Do not include real credentials, private user data, or third-party dataset material in a report.

There is currently no paid bug-bounty programme, guaranteed reward, or response-time SLA. Do not assume that a report is eligible for compensation.

## Supported release status

The latest public Python distribution is RIDPy 1.0.0. RIDPy 2.x is under development and must not be treated as a published stable release until the repository's release gates are completed. Reports affecting the current development branch or a published release will be triaged; no response-time or remediation-time SLA is promised. RID v3 is an isolated experimental package and should be reported with its exact commit and package path.

Security scans and passing CI are not substitutes for independent security review or a penetration test.
