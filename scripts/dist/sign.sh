#!/bin/sh
# sign.sh [--dry-run] ROW KIND -- sign the pushed image with cosign, by digest,
# in the canonical repository and in every mirror, and attach a signed
# attestation that names the model inside (build/dist/ROW/KIND.model.json:
# row, model, quantization, sha256 of the weights, upstream, licences).
# Run it after mirror.sh, so the mirrors hold the digest.
#
# Keyless (the default): cosign gets a short-lived certificate for the
# identity of the GitHub Actions run (OIDC) and logs the signature in the
# public transparency log. That only makes sense inside the release
# workflow, so outside GitHub Actions the script refuses unless
# KEYLESS_INTERACTIVE=1 (then cosign opens a browser and the certificate
# names a person's account).
# With a key: COSIGN_KEY=<file or KMS URI> (COSIGN_PASSWORD for a key file).
#
# The provenance and SBOM attestations buildx made are part of the image
# index, so the signature over the index digest covers them.
. "$(dirname "$0")/config.sh"
[ $# -eq 2 ] || die "usage: sign.sh [--dry-run] ROW KIND"
row "$1"; KIND=$2
dist_names; dist_version; digest "$KIND"; cert_identity
need_tool cosign
PRED="$WORK/$KIND.model.json"
[ -n "$DRY_RUN" ] || [ -s "$PRED" ] || die "no $PRED: run build-push.sh $ROW $KIND first"

if [ -n "${COSIGN_KEY:-}" ]; then
	say "# signing with the key $COSIGN_KEY"
	KEYARGS="--key $COSIGN_KEY"
else
	KEYARGS=""
	if [ -n "${ACTIONS_ID_TOKEN_REQUEST_URL:-}" ]; then
		say "# keyless signing with this workflow run's OIDC identity"
	elif [ -n "${KEYLESS_INTERACTIVE:-}" ]; then
		say "# keyless signing with an interactive login: the certificate will name that account"
	elif [ -n "$DRY_RUN" ]; then
		say "# keyless signing: outside GitHub Actions this would be refused (set COSIGN_KEY, or KEYLESS_INTERACTIVE=1)"
	else
		die "keyless signing needs the OIDC token of a GitHub Actions run (permissions: id-token: write); set COSIGN_KEY for a key, or KEYLESS_INTERACTIVE=1"
	fi
fi
# shellcheck disable=SC2086
run cosign sign --yes $KEYARGS $REFS
for R in $REFS; do
	# shellcheck disable=SC2086
	run cosign attest --yes $KEYARGS --type "$ATTEST_TYPE" --predicate "$PRED" "$R"
done
