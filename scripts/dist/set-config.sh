#!/bin/sh
# set-config.sh [--dry-run] IMAGE.img [--token-file FILE | --no-token] [KEY=VALUE ...]
# Change LLM.CFG inside a raw disk image, in place. For a deployer who takes
# a released image (which has no token) and makes a private copy of it:
#   set-config.sh my.img --token-file /path/to/token      token=<first line>
#   set-config.sh my.img threads=8 ctx=4096                other keys of LLM.CFG
#   set-config.sh my.img --no-token                        remove token=
# then imports my.img into the own account (publish-*.sh VISIBILITY=private).
# A given key replaces the line with that key, or is added. The token is
# read from a file, never from the command line, and never printed.
# Needs mtools. The image is the one mkimage.sh makes: GPT, the FAT
# partition at sector 2048.
. "$(dirname "$0")/config.sh"
[ $# -ge 1 ] || die "usage: set-config.sh [--dry-run] IMAGE.img [--token-file FILE | --no-token] [KEY=VALUE ...]"
IMG=$1; shift
[ -f "$IMG" ] || die "no such image: $IMG"
for _t in mtype mcopy; do need_tool "$_t" mtools; done
PART="$IMG@@1048576"
TOKEN_FILE=""; NO_TOKEN=""; SETS=""
while [ $# -gt 0 ]; do
	case $1 in
	--token-file) TOKEN_FILE=${2:?--token-file FILE}; shift ;;
	--no-token) NO_TOKEN=1 ;;
	token=*) die "the token is given with --token-file, not on the command line" ;;
	[a-z]*=*) case $1 in *" "*) die "no spaces in $1" ;; esac; SETS="$SETS $1" ;;
	*) die "not KEY=VALUE: $1" ;;
	esac
	shift
done
if [ -n "$TOKEN_FILE" ]; then
	[ -s "$TOKEN_FILE" ] || die "$TOKEN_FILE is empty or missing"
	[ -z "$NO_TOKEN" ] || die "--token-file and --no-token together"
fi

OLD=$(MTOOLS_SKIP_CHECK=1 mtype -i "$PART" ::/LLM.CFG 2>/dev/null) || die "$IMG: no LLM.CFG on a FAT partition at sector 2048"
TMP=$(mktemp "${TMPDIR:-/tmp}/llmcfg.XXXXXX")
trap 'rm -f "${TMP:?}"' EXIT
chmod 600 "$TMP"
{
	printf '%s\n' "$OLD" | tr -d '\r' | while IFS= read -r LINE; do
		KEY=${LINE%%=*}
		DROP=""
		case $LINE in "#"*|"") ;; *)
			for KV in $SETS; do [ "${KV%%=*}" = "$KEY" ] && DROP=1; done
			if [ "$KEY" = token ] && [ -n "$TOKEN_FILE$NO_TOKEN" ]; then DROP=1; fi ;;
		esac
		[ -n "$DROP" ] || printf '%s\n' "$LINE"
	done
	for KV in $SETS; do printf '%s\n' "$KV"; done
	if [ -n "$TOKEN_FILE" ]; then printf 'token=%s\n' "$(head -n 1 "$TOKEN_FILE" | tr -d '\r\n')"; fi
} > "$TMP"

say "# LLM.CFG of $IMG $([ -n "$DRY_RUN" ] && echo 'would read' || echo 'now reads'):"
sed -e 's/^token=..*/token=<set, not shown>/' -e 's/^/    /' "$TMP"
if [ -n "$DRY_RUN" ]; then exit 0; fi
MTOOLS_SKIP_CHECK=1 mcopy -o -i "$PART" "$TMP" ::/LLM.CFG
if grep -q '^token=.' "$TMP"; then
	say "# this image now carries a secret: keep it private, and do not attach it to a release"
fi
