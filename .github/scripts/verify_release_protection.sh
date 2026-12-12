#!/usr/bin/env bash
set -euo pipefail

: "${GH_TOKEN:?Set RID_PROTECTION_AUDIT_TOKEN as GH_TOKEN}"
: "${GITHUB_REPOSITORY:?GITHUB_REPOSITORY must be set}"

mode="${1:-}"
if [[ "$mode" != "main" && "$mode" != "publish" ]]; then
  echo "Usage: $0 main|publish" >&2
  exit 2
fi

rulesets="$(gh api "repos/${GITHUB_REPOSITORY}/rulesets?per_page=100")"
branch_ids="$(jq -r '[.[] | select(.target == "branch" and .enforcement == "active") | .id] | .[]' <<< "$rulesets")"
branch_ok=false

while IFS= read -r id; do
  [[ -n "$id" ]] || continue
  detail="$(gh api "repos/${GITHUB_REPOSITORY}/rulesets/$id")"
  if jq -e '
    .target == "branch" and
    .enforcement == "active" and
    ((.conditions.ref_name.include // []) | index("~DEFAULT_BRANCH")) != null and
    any(.rules[]?; .type == "pull_request" and
      (.parameters.required_approving_review_count // 0) == 0 and
      .parameters.require_last_push_approval == false and
      .parameters.required_review_thread_resolution == true) and
    any(.rules[]?; .type == "required_status_checks" and
      .parameters.strict_required_status_checks_policy == true and
      (([
        "Core tests (Python 3.10)",
        "Core tests (Python 3.11)",
        "Core tests (Python 3.12)",
        "Core tests (Python 3.13)",
        "benchmark-and-test",
        "optional-gnn-smoke",
        "package"
      ] - ((.parameters.required_status_checks // []) | map(.context))) | length) == 0) and
    any(.rules[]?; .type == "deletion") and
    any(.rules[]?; .type == "non_fast_forward") and
    ((.bypass_actors // []) | length) == 0
  ' <<< "$detail" >/dev/null; then
    branch_ok=true
    break
  fi
done <<< "$branch_ids"

if [[ "$branch_ok" != true ]]; then
  echo "Refusing release: no active default-branch ruleset matches the solo-maintainer policy, strict required checks, deletion/force-push protection, and zero bypass actors." >&2
  exit 1
fi

echo "Verified active default-branch ruleset (zero approvals; latest-push approval disabled; conversation resolution and strict checks required)."

if [[ "$mode" == "publish" ]]; then
  tag_ids="$(jq -r '[.[] | select(.target == "tag" and .enforcement == "active") | .id] | .[]' <<< "$rulesets")"
  tag_ok=false

  while IFS= read -r id; do
    [[ -n "$id" ]] || continue
    detail="$(gh api "repos/${GITHUB_REPOSITORY}/rulesets/$id")"
    if jq -e '
      .target == "tag" and
      .enforcement == "active" and
      ((.conditions.ref_name.include // []) | index("refs/tags/v*")) != null and
      any(.rules[]?; .type == "update") and
      any(.rules[]?; .type == "deletion") and
      ((.bypass_actors // []) | length) == 0
    ' <<< "$detail" >/dev/null; then
      tag_ok=true
      break
    fi
  done <<< "$tag_ids"

  if [[ "$tag_ok" != true ]]; then
    echo "Refusing publication: configure an active refs/tags/v* ruleset blocking updates and deletion, with zero bypass actors." >&2
    exit 1
  fi
  echo "Verified immutable stable-tag ruleset."
fi
