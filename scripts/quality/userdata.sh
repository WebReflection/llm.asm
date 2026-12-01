#!/bin/bash
# userdata.sh -- user data of the instance that measures (arm64 Amazon Linux
# 2023). The @NAME@ fields are filled in by 1-run.sh. Needs S3 read/write on
# the bucket (instance profile) and outbound HTTPS (dnf, GitHub for llama.cpp,
# Hugging Face for the text).
#
# Unpacks the uploaded source, runs scripts/quality/run.sh, copies its output
# directory to S3 and writes `done` or `failed` to <run>/status. The log goes
# to S3 every minute. The workstation terminates the instance; as a guard
# against a workstation that went away the instance halts itself @MAX_HOURS@
# hours after boot and 10 minutes after it has finished.
set -uxo pipefail
export HOME=/root
S3="s3://@BUCKET@/@QPREFIX@/@RUN@"
W=/var/tmp/quality
mkdir -p $W && cd $W
exec > >(tee $W/instance.log) 2>&1
shutdown -h +$((@MAX_HOURS@ * 60)) || true
UPLOADER=""
finish() {      # $1 = status word
	[ -z "$UPLOADER" ] || kill "$UPLOADER" 2>/dev/null || true
	aws s3 cp --recursive --only-show-errors $W/out "$S3/out" || true
	aws s3 cp --only-show-errors $W/instance.log "$S3/instance.log" || true
	echo "$1" | aws s3 cp - "$S3/status" || true
	shutdown -c || true
	shutdown -h +10 || true
}
trap 'finish failed' ERR
set -e
( while sleep 60; do aws s3 cp --only-show-errors $W/instance.log "$S3/instance.log" || true; done ) &
UPLOADER=$!

dnf install -y tar gzip
aws s3 cp --only-show-errors "$S3/src.tgz" src.tgz
mkdir -p src && tar -xzf src.tgz -C src
echo "@COMMIT@" > src/.quality-commit

export MODELS="@MODELS@"
export LLAMA_REPO="@LLAMA_REPO@" LLAMA_TAG="@LLAMA_TAG@" LLAMA_COMMIT="@LLAMA_COMMIT@"
export WIKI_URL="@WIKI_URL@" WIKI_SHA256="@WIKI_SHA256@"
export N_TOKENS="@N_TOKENS@" CTX="@CTX@" EXACT_CHUNKS="@EXACT_CHUNKS@" CROSS_CHUNKS="@CROSS_CHUNKS@"
export BUDGET_S="@BUDGET_S@" THREADS="@THREADS@"
WORK=$W MODEL_SRC="s3://@BUCKET@/@MODEL_PREFIX@" INSTALL_DEPS=1 META="@TYPE@" bash src/scripts/quality/run.sh

trap - ERR
finish done
