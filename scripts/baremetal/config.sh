# config.sh -- settings shared by the EC2 bare-metal test scripts (sourced).
# Override any of these in the environment. Nothing here talks to AWS.
#
# Order of use (docs/BAREMETAL.md, "EC2 test rig"):
#   1-upload-source.sh   2-make-ami.sh   3-launch.sh TYPE   4-console.sh
#   5-http-test.sh       6-cleanup.sh
# Measurements: 7-coldstart.sh TYPE, 8-linux-baseline.sh TYPE
set -eu

# Account settings (AWS_PROFILE, BUCKET, LAUNCH) come from the environment or
# from config.local.sh beside this file, which is not in the repository.
[ -f "$(dirname "$0")/config.local.sh" ] && . "$(dirname "$0")/config.local.sh"
: "${AWS_PROFILE:=default}"
: "${AWS_REGION:=us-west-2}"
: "${BUCKET:?set BUCKET: the S3 bucket of this rig (environment or config.local.sh)}"
: "${MODEL_KEY:=in/qwen3-0.6b-q8_0.asmbin}"      # key of the .asmbin in $BUCKET: check it
: "${PREFIX:=baremetal}"                        # everything this rig writes goes under s3://$BUCKET/$PREFIX/
: "${LAUNCH:?set LAUNCH: a script that launches an instance, called as LAUNCH <type> <arm64|x86_64> <userdata file>}"
: "${HELPER_TYPE:=c7g.large}"
: "${HTTP_PORT:=8080}"
: "${PROMPT:=Explain how a CPU cache works in 3 concise sentences.}"
: "${MAX_TOKENS:=48}"
: "${VOLUME_GIB:=2}"                            # must hold the disk image (0.6B model: 0.7 GiB)
export AWS_PROFILE AWS_REGION AWS_DEFAULT_REGION="$AWS_REGION"

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
STATE="$HERE/.state"                            # ids of what was created, one file each
OUT="$HERE/out"
mkdir -p "$STATE" "$OUT"

# one run id per source upload; later steps reuse it
if [ -f "$STATE/run" ]; then RUN=$(cat "$STATE/run"); else RUN=""; fi
S3="s3://$BUCKET/$PREFIX"

put() { printf '%s\n' "$2" > "${STATE:?}/${1:?}"; }
get() { cat "${STATE:?}/${1:?}" 2>/dev/null || true; }
del() { rm -f "${STATE:?}/${1:?}"; }
need() { [ -n "$(get "$1")" ] || { echo "missing $STATE/$1: run $2 first" >&2; exit 1; }; }

# ensure_sg: print the id of the run's security group, creating it if needed
# (HTTP port open to this machine's public address only)
ensure_sg() {
	_sg=$(get sg)
	if [ -z "$_sg" ]; then
		_ip=${MYIP:-$(curl -fsS https://checkip.amazonaws.com)}
		_vpc=$(aws ec2 describe-vpcs --filters Name=isDefault,Values=true --query 'Vpcs[0].VpcId' --output text)
		_sg=$(aws ec2 create-security-group --group-name "llm-asm-baremetal-$RUN" \
		      --description "llm.asm bare-metal test: HTTP from one address" --vpc-id "$_vpc" \
		      --query GroupId --output text)
		put sg "$_sg"
		aws ec2 authorize-security-group-ingress --group-id "$_sg" --protocol tcp --port "$HTTP_PORT" \
		    --cidr "$_ip/32" >/dev/null
	fi
	printf '%s\n' "$_sg"
}
