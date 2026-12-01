# config.sh -- settings shared by the distribution scripts (sourced).
# Nothing here talks to a registry or a cloud. docs/DISTRIBUTION.md has the plan.
#
# No name, account or registry is built in. They come from the environment
# or from config.local.sh beside this file, which git ignores:
#   PROJECT           project name: image names, file names, cloud resource names
#   OWNER             account or organisation on the canonical registry
#   REGISTRY          canonical registry host (default ghcr.io)
#   IMAGE_NAME        repository name on the registry (default $PROJECT)
#   SOURCE_URL        source repository URL (default https://github.com/$OWNER/$PROJECT)
#   VERSION           engine version without the v (default: from the tag v* on HEAD)
#   MIRRORS           mirror repositories, space separated, e.g.
#                     "public.ecr.aws/ALIAS/NAME docker.io/ACCOUNT/NAME"
#   COPYRIGHT_NOTICE  copyright line for this project's own code in the notices
#   LABEL_NS          prefix of the model labels (default io.github.$OWNER.$PROJECT)
# Every script takes --dry-run as its first argument: it prints the commands
# that change something instead of running them.
set -eu

DIST=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$DIST/../.." && pwd)
# shellcheck source=/dev/null
[ -f "$DIST/config.local.sh" ] && . "$DIST/config.local.sh"

DRY_RUN=${DRY_RUN:-}
if [ "${1:-}" = --dry-run ]; then DRY_RUN=1; shift; fi

die() { echo "$(basename "$0"): $*" >&2; exit 1; }
say() { printf '%s\n' "$*"; }

# q WORD...: the words quoted for a shell, on one line
q() {
	_out=""
	for _w in "$@"; do
		case $_w in
		*[!A-Za-z0-9_./:=@%+,-]*|"") _w="'$(printf '%s' "$_w" | sed "s/'/'\\\\''/g")'" ;;
		esac
		_out="$_out${_out:+ }$_w"
	done
	printf '%s\n' "$_out"
}
# run CMD...: run it, or under --dry-run print it
run() {
	if [ -n "$DRY_RUN" ]; then printf '+ %s\n' "$(q "$@")"; else "$@"; fi
}
# have TOOL: is it on the PATH (under --dry-run a missing tool is only reported)
need_tool() {
	command -v "$1" >/dev/null 2>&1 && return 0
	if [ -n "$DRY_RUN" ]; then say "# note: $1 is not installed here"; return 0; fi
	die "$1 is needed${2:+ ($2)}"
}
need_var() {
	eval "_v=\${$1:-}"
	[ -n "$_v" ] || die "set $1: $2 (environment or scripts/dist/config.local.sh)"
}

# names: lower case, no spaces
check_name() {
	case $2 in
	""|*[!a-z0-9._/-]*) die "$1='$2' must be lower-case letters, digits, . _ - only" ;;
	esac
}

dist_names() {
	need_var PROJECT "the project name"
	need_var OWNER "the account or organisation on the registry"
	: "${REGISTRY:=ghcr.io}"
	: "${IMAGE_NAME:=$PROJECT}"
	: "${SOURCE_URL:=https://github.com/$OWNER/$PROJECT}"
	: "${LABEL_NS:=io.github.$OWNER.$PROJECT}"
	: "${MIRRORS:=}"
	check_name PROJECT "$PROJECT"; check_name OWNER "$OWNER"
	check_name REGISTRY "$REGISTRY"; check_name IMAGE_NAME "$IMAGE_NAME"
	IMAGE_REPO="$REGISTRY/$OWNER/$IMAGE_NAME"
	for _m in $MIRRORS; do check_name MIRRORS "$_m"; done
}

# the version: $VERSION, or the tag v* that points at HEAD
dist_version() {
	if [ -z "${VERSION:-}" ]; then
		VERSION=$(git -C "$REPO" describe --tags --exact-match --match 'v[0-9]*' HEAD 2>/dev/null || true)
		VERSION=${VERSION#v}
	fi
	[ -n "$VERSION" ] || die "set VERSION (e.g. 0.1.0): HEAD carries no tag v*"
	case $VERSION in
	v*) die "VERSION is given without the v" ;;
	[0-9]*.[0-9]*.[0-9]*) ;;
	*) die "VERSION='$VERSION' is not MAJOR.MINOR.PATCH[-suffix]" ;;
	esac
	case $VERSION in *[!A-Za-z0-9.-]*) die "VERSION='$VERSION' has a character a tag cannot carry" ;; esac
}
# the commit an artifact is built from; a build from a changed tree is refused
dist_revision() {
	REVISION=$(git -C "$REPO" rev-parse HEAD)
	if [ -n "$(git -C "$REPO" status --porcelain --untracked-files=no)" ]; then
		[ -n "${ALLOW_DIRTY:-}" ] || [ -n "$DRY_RUN" ] || die "the tree has uncommitted changes (ALLOW_DIRTY=1 to build anyway)"
		REVISION="$REVISION-dirty"
	fi
}

# row ROW: the fields of scripts/dist/models.tsv as R_MODEL R_QUANT R_KIND
# R_ARCH R_UPSTREAM R_REVISION R_EXTRA R_PLATFORMS R_FORMS R_SHIP
row() {
	ROW=${1:?the model row (first column of scripts/dist/models.tsv)}
	_line=$(awk -F '\t' -v r="$ROW" 'NR > 1 && $1 == r' "$DIST/models.tsv")
	[ -n "$_line" ] || die "no row '$ROW' in scripts/dist/models.tsv; rows: $(awk -F '\t' 'NR > 1 {printf "%s ", $1}' "$DIST/models.tsv")"
	_tab=$(printf '\t')
	IFS=$_tab read -r _r R_MODEL R_QUANT R_KIND R_ARCH R_UPSTREAM R_REVISION R_EXTRA R_PLATFORMS R_FORMS R_SHIP <<EOF
$_line
EOF
	[ "$R_REVISION" = unpinned ] && R_REVISION=""
	[ "$R_EXTRA" = - ] && R_EXTRA=""
	WORK="$REPO/build/dist/$ROW"
	return 0
}
has_form() { case ",$R_FORMS," in *",$1,"*) return 0 ;; esac; return 1; }

sha256_of() { sha256sum "$1" | cut -d ' ' -f 1; }

# tags of one image: T_VERSION is never moved, T_MOVING follow the newest release
tags() {  # tags KIND
	T_VERSION="$1-$ROW-v$VERSION"
	T_MOVING="$1-$ROW"
	[ "$R_QUANT" = q8_0 ] && T_MOVING="$T_MOVING $1-$R_MODEL"
	return 0
}

# digest KIND: DIGEST and REFS (canonical first, then the mirrors) of the
# image build-push.sh pushed for the current row
digest() {
	if [ -n "${DIGEST:-}" ]; then :
	elif [ -s "$WORK/$1.digest" ]; then DIGEST=$(cat "$WORK/$1.digest")
	elif [ -n "$DRY_RUN" ]; then DIGEST="sha256:DIGEST-OF-$1-$ROW"
	else die "no $WORK/$1.digest: run build-push.sh $ROW $1 first (or DIGEST=sha256:...)"
	fi
	REFS="$IMAGE_REPO@$DIGEST"
	for _m in $MIRRORS; do REFS="$REFS $_m@$DIGEST"; done
}

# signing identity. Keyless: the certificate names the workflow that signed.
#   COSIGN_KEY     a key reference for cosign sign --key (file, KMS URI): signing with a key
#   COSIGN_PUBKEY  the public key for verification with a key
#   CERT_IDENTITY_REGEXP, CERT_ISSUER   what a keyless certificate must say
cert_identity() {
	: "${CERT_ISSUER:=https://token.actions.githubusercontent.com}"
	: "${RELEASE_WORKFLOW:=.github/workflows/release.yml}"
	if [ -z "${CERT_IDENTITY_REGEXP:-}" ]; then
		CERT_IDENTITY_REGEXP="^$(printf '%s/%s' "$SOURCE_URL" "$RELEASE_WORKFLOW" | sed 's/[.]/\\./g')@refs/tags/v[0-9].*\$"
	fi
	: "${ATTEST_TYPE:=$SOURCE_URL/attestations/model/v1}"
}
