# config.sh -- settings shared by the Google Cloud bare-metal test scripts
# (sourced). Override any of these in the environment. Nothing here talks to
# Google Cloud.
#
# Order of use (docs/BAREMETAL.md, "Google Cloud scripts"):
#   0-check.sh   1-upload-source.sh   2-make-image.sh   3-launch.sh TYPE
#   4-console.sh   5-http-test.sh   7-stop.sh   6-cleanup.sh
set -eu

# Account settings (CLOUDSDK_CONFIG, PROJECT) come from the environment or
# from config.local.sh beside this file, which is not in the repository.
[ -f "$(dirname "$0")/config.local.sh" ] && . "$(dirname "$0")/config.local.sh"
: "${CLOUDSDK_CONFIG:=$HOME/.config/gcloud}"    # gcloud's own default
: "${PROJECT:?set PROJECT: the Google Cloud project id (environment or config.local.sh)}"
: "${ZONE:=us-central1-a}"
: "${BUCKET:=llm-asm-bm-$PROJECT}"            # created by 1-upload-source.sh if it does not exist
: "${PREFIX:=baremetal}"                        # what a run writes goes under gs://$BUCKET/$PREFIX/<run>/
: "${MODEL:=}"                                  # the .asmbin on this machine; kept in the bucket as in/<file name>
: "${NETWORK:=default}"
: "${HELPER_TYPE:=c4a-standard-2}"
: "${HELPER_IMAGE_FAMILY:=debian-12-arm64}"
: "${HELPER_IMAGE_PROJECT:=debian-cloud}"
: "${MAX_RUN:=7200s}"                           # every instance of the rig is deleted by Compute Engine after this; empty: no limit
: "${HTTP_PORT:=8080}"
: "${PROMPT:=Explain how a CPU cache works in 3 concise sentences.}"
: "${MAX_TOKENS:=48}"
: "${GVNIC:=}"                                  # gqi-qpl | gqi-rda | dqo-qpl | dqo-rda: gvnic= in LLM.CFG
REGION=${ZONE%-*}
export CLOUDSDK_CONFIG CLOUDSDK_CORE_PROJECT="$PROJECT" CLOUDSDK_CORE_DISABLE_PROMPTS=1

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../../.." && pwd)
STATE="$HERE/.state"                            # names of what was created, one file each
OUT="$HERE/out"
mkdir -p "$STATE" "$OUT"

put() { printf '%s\n' "$2" > "${STATE:?}/${1:?}"; }
get() { cat "${STATE:?}/${1:?}" 2>/dev/null || true; }
del() { rm -f "${STATE:?}/${1:?}"; }
need() { [ -n "$(get "$1")" ] || { echo "missing $STATE/$1: run $2 first" >&2; exit 1; }; }

# one run id from 1-upload-source.sh until 6-cleanup.sh; every name derives from it
RUN=$(get run)
GS="gs://$BUCKET/$PREFIX/$RUN"
NAME="llm-asm-bm-$RUN"                          # image, firewall rule, network tag; instances add a suffix
LABELS="rig=llm-asm-baremetal,run=$RUN"

# boot disk type a machine series takes: C4A and N4A have Hyperdisk only, T2A Persistent Disk only
disk_type() {
	case "$1" in
	t2a-*) echo "${BOOT_DISK_TYPE:-pd-balanced}" ;;
	*) echo "${BOOT_DISK_TYPE:-hyperdisk-balanced}" ;;
	esac
}
# exists KIND NAME [flags]: does the resource exist?
exists() {
	_kind=$1; shift
	case "$_kind" in
	instance) gcloud compute instances describe "$@" --zone "$ZONE" --format='value(name)' >/dev/null 2>&1 ;;
	image) gcloud compute images describe "$@" --format='value(name)' >/dev/null 2>&1 ;;
	firewall) gcloud compute firewall-rules describe "$@" --format='value(name)' >/dev/null 2>&1 ;;
	bucket) gcloud storage buckets describe "gs://$1" --format='value(name)' >/dev/null 2>&1 ;;
	object) gcloud storage objects describe "$1" --format='value(name)' >/dev/null 2>&1 ;;
	esac
}
# limit flags for an instance: Compute Engine deletes it after $MAX_RUN whatever this machine does
limit_flags() {
	[ -n "$MAX_RUN" ] && printf '%s\n' "--max-run-duration=$MAX_RUN" "--instance-termination-action=DELETE"
	return 0
}
