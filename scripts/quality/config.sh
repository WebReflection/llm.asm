# config.sh -- settings of the workstation scripts of the quality comparison
# (sourced). Override any of these in the environment. Nothing here talks to AWS.
#
#   1-run.sh [TYPE]     upload the source, launch an instance, wait, fetch the results, terminate it
#   2-cleanup.sh [--s3] terminate a leftover instance; --s3 also deletes the run's files in S3
#
# Account settings (AWS_PROFILE, BUCKET, LAUNCH) come from the environment or
# from config.local.sh beside this file or beside scripts/baremetal/config.sh;
# that file is not in the repository. The instance needs S3 read/write on the
# bucket (instance profile), as the bare-metal rig's helper does.
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
if [ -f "$HERE/config.local.sh" ]; then . "$HERE/config.local.sh"
elif [ -f "$HERE/../baremetal/config.local.sh" ]; then . "$HERE/../baremetal/config.local.sh"; fi
. "$HERE/defaults.sh"
: "${AWS_PROFILE:=default}"
: "${AWS_REGION:=us-west-2}"
: "${BUCKET:?set BUCKET: the S3 bucket of this rig (environment or config.local.sh)}"
: "${LAUNCH:?set LAUNCH: a script that launches an instance, called as LAUNCH <type> <arm64|x86_64> <userdata file>}"
: "${QPREFIX:=quality}"                 # everything a run writes goes under s3://$BUCKET/$QPREFIX/<run>/
: "${MODEL_PREFIX:=in}"                 # the GGUF files are s3://$BUCKET/$MODEL_PREFIX/<name>
: "${MAX_HOURS:=6}"                     # the instance halts itself after this long, whatever happens
export AWS_PROFILE AWS_REGION AWS_DEFAULT_REGION="$AWS_REGION"

STATE="$HERE/.state"                    # ids of what was created, one file each
OUT="$HERE/out"
mkdir -p "$STATE" "$OUT"
S3="s3://$BUCKET/$QPREFIX"

put() { printf '%s\n' "$2" > "${STATE:?}/${1:?}"; }
get() { cat "${STATE:?}/${1:?}" 2>/dev/null || true; }
del() { rm -f "${STATE:?}/${1:?}"; }
