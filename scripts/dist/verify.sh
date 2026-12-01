#!/bin/sh
# verify.sh [--dry-run] IMAGE          verify a container image
# verify.sh [--dry-run] --raw FILE     verify a raw disk image file
#
# What a user runs. IMAGE is any reference (canonical registry or a mirror,
# a tag or @sha256:...). It checks, with cosign:
#   1. the signature over the image digest, made by the project's release
#      workflow (keyless) or by the project's key (COSIGN_PUBKEY=file);
#   2. the signed attestation that names the model inside, and prints it:
#      model, quantization, sha256 of the weights, upstream, licences;
# and then lists the provenance and SBOM attestations buildx attached, if
# docker is at hand. --raw checks FILE against FILE.sha256 and, if it is
# there, the signature bundle FILE.sigstore.json.
#
# The signer is fixed by SOURCE_URL (or PROJECT and OWNER): the certificate
# must come from SOURCE_URL/.github/workflows/release.yml at a tag v*.
# CERT_IDENTITY_REGEXP overrides that. The same with cosign alone:
#   cosign verify IMAGE \
#     --certificate-identity-regexp '^https://github\.com/OWNER/PROJECT/\.github/workflows/release\.yml@refs/tags/v' \
#     --certificate-oidc-issuer https://token.actions.githubusercontent.com
. "$(dirname "$0")/config.sh"
MODE=image
if [ "${1:-}" = --raw ]; then MODE=raw; shift; fi
[ $# -eq 1 ] || die "usage: verify.sh [--dry-run] IMAGE | --raw FILE"
if [ -z "${SOURCE_URL:-}" ]; then dist_names; fi
cert_identity
if [ -n "${COSIGN_PUBKEY:-}" ]; then
	IDARGS="--key $COSIGN_PUBKEY"
else
	IDARGS="--certificate-identity-regexp $CERT_IDENTITY_REGEXP --certificate-oidc-issuer $CERT_ISSUER"
fi

if [ "$MODE" = raw ]; then
	F=$1
	[ -f "$F" ] || die "no such file: $F"
	[ -f "$F.sha256" ] || die "no $F.sha256 beside the image"
	WANT=$(cut -d ' ' -f 1 < "$F.sha256")
	GOT=$(sha256_of "$F")
	[ "$WANT" = "$GOT" ] || die "$F: sha256 is $GOT, $F.sha256 says $WANT"
	say "$F: sha256 $GOT matches"
	if [ -f "$F.sigstore.json" ]; then
		need_tool cosign
		# shellcheck disable=SC2086
		run cosign verify-blob --bundle "$F.sigstore.json" $IDARGS "$F"
	else
		say "$F: no signature bundle ($F.sigstore.json) beside it: checksum only"
	fi
	exit 0
fi

REF=$1
need_tool cosign
if [ -n "$DRY_RUN" ]; then
	# shellcheck disable=SC2086
	run cosign verify $IDARGS "$REF"
else
	# shellcheck disable=SC2086
	cosign verify $IDARGS "$REF" > /dev/null || die "$REF: no valid signature by the expected signer"
	say "$REF: signature ok"
fi
if [ -n "$DRY_RUN" ]; then
	# shellcheck disable=SC2086
	run cosign verify-attestation --type "$ATTEST_TYPE" $IDARGS "$REF"
	say "+ print the model attestation's predicate"
else
	# shellcheck disable=SC2086
	cosign verify-attestation --type "$ATTEST_TYPE" $IDARGS "$REF" 2>/dev/null |
	python3 -c '
import base64, json, sys
n = 0
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    p = json.loads(base64.b64decode(json.loads(line)["payload"])).get("predicate", {})
    if isinstance(p, dict) and "Data" in p and len(p) <= 2:   # cosign wraps a custom predicate
        try: p = json.loads(p["Data"])
        except (TypeError, ValueError): pass
    print(json.dumps(p, indent=2, sort_keys=True)); n += 1
sys.exit(0 if n else 1)' || die "$REF: no model attestation by the expected signer"
	say "$REF: model attestation ok"
fi
if command -v docker >/dev/null 2>&1; then
	run docker buildx imagetools inspect "$REF" --format '{{ range $p, $v := .Provenance }}{{ $p }}: provenance {{ end }}{{ range $p, $v := .SBOM }}{{ $p }}: sbom {{ end }}' || true
fi
