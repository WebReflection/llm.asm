#!/bin/sh
# build-push.sh [--dry-run] ROW KIND -- build one multi-arch image of one model
# row and push it to the canonical registry under its version tag.
#   ROW    a row of scripts/dist/models.tsv, e.g. qwen3-0.6b-q8_0
#   KIND   server or eval
#   WEIGHTS=FILE   the model file that goes into the image as it is: an
#                  exported .asmbin, or a stock .gguf for a gguf row. A Kev
#                  row also needs FILE.kev beside it (export_weights.py --kev).
#
# It wraps `make image-<KIND>-multi` (docker buildx) and adds: the licence
# texts and the notice (/licenses), OCI labels (source, revision, version,
# licenses, model name and the sha256 of the weights), a provenance and an
# SBOM attestation made by buildx. The digest pushed is written to
# build/dist/ROW/KIND.digest for sign.sh, mirror.sh, verify.sh and promote.sh.
#
# Only the version tag (KIND-ROW-vVERSION) is pushed, and never over an
# existing one. The moving tags are set by promote.sh, after signing.
#   OCI_OUT=file.tar   write an OCI layout archive instead of pushing
#   FORCE_TAG=1        push although the version tag exists
# Needs docker with buildx and a builder that can export a multi-platform
# image (docker buildx create --use), and a login on $REGISTRY.
. "$(dirname "$0")/config.sh"
[ $# -eq 2 ] || die "usage: build-push.sh [--dry-run] ROW KIND   (WEIGHTS=file)"
row "$1"; KIND=$2
case $KIND in server|eval) ;; *) die "KIND is server or eval" ;; esac
has_form "$KIND" || die "row $ROW has no $KIND image (forms: $R_FORMS)"
dist_names; dist_version; dist_revision; tags "$KIND"
need_tool docker "with the buildx plugin"
need_var WEIGHTS "the model file of row $ROW (.asmbin or .gguf)"
[ -f "$WEIGHTS" ] || die "WEIGHTS=$WEIGHTS is not a file (export the model first: docs/MODELS.md)"
case "$R_KIND:$WEIGHTS" in
gguf:*.gguf|export:*.asmbin|kev:*.asmbin) ;;
*) die "row $ROW is of kind $R_KIND: WEIGHTS must be $([ "$R_KIND" = gguf ] && echo a .gguf || echo an .asmbin) file" ;;
esac
if [ "$R_KIND" = kev ]; then
	[ -f "$WEIGHTS.kev" ] || die "row $ROW needs the head file $WEIGHTS.kev (export_weights.py --kev writes it)"
fi
: "${OCI_OUT:=}"
IMAGE="$IMAGE_REPO:$T_VERSION"

say "# row $ROW ($R_MODEL, $R_QUANT, $R_KIND), $KIND image for $R_PLATFORMS"
say "# image $IMAGE"
[ "$R_SHIP" = yes ] || say "# note: models.tsv marks this row '$R_SHIP' (docs/DISTRIBUTION.md, model matrix)"

# 1. the weights as the only file of the build context, their checksum
STAGE="$WORK/weights-$KIND"
SHA=$(sha256_of "$WEIGHTS")
BYTES=$(wc -c < "$WEIGHTS" | tr -d ' ')
say "# weights $WEIGHTS: $BYTES bytes, sha256 $SHA"
EXT=${WEIGHTS##*.}
if [ -z "$DRY_RUN" ]; then
	mkdir -p "$STAGE"
	find "$STAGE" -maxdepth 1 -type f -name 'model.*' -delete
	ln "$WEIGHTS" "$STAGE/model.$EXT" 2>/dev/null || cp "$WEIGHTS" "$STAGE/model.$EXT"
	if [ "$R_KIND" = kev ]; then ln "$WEIGHTS.kev" "$STAGE/model.$EXT.kev" 2>/dev/null || cp "$WEIGHTS.kev" "$STAGE/model.$EXT.kev"; fi
else
	say "+ stage $WEIGHTS as $STAGE/model.$EXT"
fi

# 2. licence texts and notice
LIC="$WORK/licenses-$KIND"
if [ -n "$DRY_RUN" ]; then
	say "+ $(q sh "$DIST/licenses.sh" "$ROW" "$KIND" "$LIC")"
else
	sh "$DIST/licenses.sh" "$ROW" "$KIND" "$LIC"
fi

# 3. never move a version tag
if [ -z "$OCI_OUT" ] && [ -z "${FORCE_TAG:-}" ]; then
	if [ -n "$DRY_RUN" ]; then
		say "+ docker buildx imagetools inspect $IMAGE   # must fail: the tag must not exist yet"
	elif docker buildx imagetools inspect "$IMAGE" >/dev/null 2>&1; then
		die "$IMAGE exists: a version tag is not moved (new VERSION, or FORCE_TAG=1)"
	fi
fi

# 4. labels and build flags. They pass through make into a shell, so no
#    value may hold a quote, a $ or a backslash.
LICENSES="MIT AND Apache-2.0"
[ "$KIND" = server ] && LICENSES="MIT AND Apache-2.0 AND BSD-3-Clause"
CREATED=$(git -C "$REPO" show -s --format=%cI HEAD)
META="$WORK/$KIND.metadata.json"
FLAGS=""
flag() {
	case $1 in *"'"*|*'$'*|*'\'*|*'"'*) die "a build flag holds a quote, \$ or backslash: $1" ;; esac
	FLAGS="$FLAGS${FLAGS:+ }'$1'"
}
label() { flag --label; flag "$1=$2"; }
label org.opencontainers.image.title "$PROJECT-$KIND"
label org.opencontainers.image.source "$SOURCE_URL"
label org.opencontainers.image.revision "$REVISION"
label org.opencontainers.image.version "$VERSION"
label org.opencontainers.image.created "$CREATED"
label org.opencontainers.image.licenses "$LICENSES"
label org.opencontainers.image.ref.name "$T_VERSION"
label "$LABEL_NS.model.name" "$R_MODEL"
label "$LABEL_NS.model.quant" "$R_QUANT"
label "$LABEL_NS.model.sha256" "$SHA"
label "$LABEL_NS.model.bytes" "$BYTES"
label "$LABEL_NS.model.format" "$EXT"
label "$LABEL_NS.model.upstream" "$R_UPSTREAM${R_REVISION:+@$R_REVISION}"
[ -n "$R_EXTRA" ] && label "$LABEL_NS.model.upstream.extra" "$R_EXTRA"
flag --build-context; flag "licenses=$LIC"
flag --build-arg; flag "MODEL_ARCH=$R_ARCH"
if [ "$R_KIND" = kev ] && [ "$KIND" = server ]; then flag --build-arg; flag "KEV_HEAD=/model/model.asmbin.kev"; fi
flag --provenance=mode=max
flag --sbom=true
flag --metadata-file; flag "$META"

if [ -z "$DRY_RUN" ]; then
	: > "$META"
	: > "${WORK:?}/${KIND:?}.digest"
fi
set -- make -C "$REPO" "image-$KIND-multi" "IMAGE=$IMAGE" "WEIGHTS=$STAGE" "MODEL_NAME=$R_MODEL" \
	"PLATFORMS=$R_PLATFORMS" "DOCKER_FLAGS=$FLAGS"
[ -n "$OCI_OUT" ] && set -- "$@" "OCI_OUT=$OCI_OUT"
run "$@"

# 5. the digest of what was pushed
if [ -n "$DRY_RUN" ]; then
	say "+ read containerimage.digest from $META into $WORK/$KIND.digest"
	exit 0
fi
DIGEST=$(python3 -c 'import json,sys
try: print(json.load(open(sys.argv[1])).get("containerimage.digest",""))
except ValueError: print("")' "$META")
case $DIGEST in sha256:*) ;; *) die "no containerimage.digest in $META" ;; esac
printf '%s\n' "$DIGEST" > "$WORK/$KIND.digest"
printf '{"row":"%s","kind":"%s","model":"%s","quant":"%s","format":"%s","bytes":%s,"sha256":"%s","upstream":"%s","upstream_revision":"%s","extra_upstream":"%s","version":"%s","revision":"%s","licenses":"%s"}\n' \
	"$ROW" "$KIND" "$R_MODEL" "$R_QUANT" "$EXT" "$BYTES" "$SHA" "$R_UPSTREAM" "$R_REVISION" "$R_EXTRA" "$VERSION" "$REVISION" "$LICENSES" \
	> "$WORK/$KIND.model.json"
if [ -n "$OCI_OUT" ]; then say "$OCI_OUT: $DIGEST (not pushed)"; else say "$IMAGE_REPO@$DIGEST pushed as $T_VERSION"; fi
