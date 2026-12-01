# config.sh -- settings shared by the EC2 bare-metal test scripts (sourced).
# Override any of these in the environment. Nothing here talks to AWS.
#
# Order of use (docs/BAREMETAL.md, "EC2 test rig"):
#   1-upload-source.sh   2-make-ami.sh   3-launch.sh TYPE   4-console.sh
#   5-http-test.sh       6-cleanup.sh
# Measurements: 7-coldstart.sh TYPE, 8-linux-baseline.sh TYPE
#
# Another model: RIG=<name> keeps a second set of ids and results (.state-<name>,
# out-<name>) beside the default one. MODEL_KEY is given once, to
# 1-upload-source.sh; the later steps of that rig read it from the state:
#   RIG=q4k MODEL_KEY=in/<model>.asmbin ./1-upload-source.sh
#   RIG=q4k ./2-make-ami.sh;  RIG=q4k ./7-coldstart.sh c7g.xlarge 3;  RIG=q4k ./6-cleanup.sh
set -eu

# Account settings (AWS_PROFILE, BUCKET, LAUNCH) come from the environment or
# from config.local.sh beside this file, which is not in the repository.
[ -f "$(dirname "$0")/config.local.sh" ] && . "$(dirname "$0")/config.local.sh"
: "${AWS_PROFILE:=default}"
: "${AWS_REGION:=us-west-2}"
: "${BUCKET:?set BUCKET: the S3 bucket of this rig (environment or config.local.sh)}"
: "${PREFIX:=baremetal}"                        # everything this rig writes goes under s3://$BUCKET/$PREFIX/
: "${LAUNCH:?set LAUNCH: a script that launches an instance, called as LAUNCH <type> <arm64|x86_64> <userdata file>}"
: "${HELPER_TYPE:=c7g.large}"
: "${HTTP_PORT:=8080}"
: "${PROMPT:=Explain how a CPU cache works in 3 concise sentences.}"
: "${MAX_TOKENS:=48}"
: "${VOLUME_GIB:=}"                             # volume for the disk image; empty: the model's size plus 1 GiB, rounded up
export AWS_PROFILE AWS_REGION AWS_DEFAULT_REGION="$AWS_REGION"

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
: "${RIG:=}"
STATE="$HERE/.state${RIG:+-$RIG}"               # ids of what was created, one file each
OUT="$HERE/out${RIG:+-$RIG}"
mkdir -p "$STATE" "$OUT"

# key of the model file in $BUCKET (any file the engine loads: .asmbin with Q8_0,
# Q4_K, Q4_0 or Qwen3.5, or a Qwen3 GGUF file) and the model id the API reports; remembered by 1-upload-source.sh
: "${MODEL_KEY:=$(cat "$STATE/model-key" 2>/dev/null || echo in/qwen3-0.6b-q8_0.asmbin)}"
_base=${MODEL_KEY##*/}
[ "$MODEL_KEY" = in/qwen3-0.6b-q8_0.asmbin ] && _base=qwen3-0.6b.asmbin
_base=${_base%.asmbin}
: "${MODEL_NAME:=$(cat "$STATE/model-name" 2>/dev/null || echo "${_base%.gguf}")}"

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
