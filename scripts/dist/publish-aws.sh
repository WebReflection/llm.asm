#!/bin/sh
# publish-aws.sh [--dry-run] ROW -- the released raw image of a row as an
# arm64 UEFI AMI, copied to each region of PUBLISH_REGIONS and made public.
# Refuses to run without PUBLISH=yes; first it prints what it would create.
#
#   AWS_PROFILE (default: default), AWS_REGION (home region, default us-west-2)
#   BUCKET            an S3 bucket in the home region for the upload (required)
#   PUBLISH_REGIONS   regions that get a copy (default: the home region only)
#   VISIBILITY        public (default) or private (your own account only)
#   IMG               the image file (default: what raw-image.sh built)
#   SNAPSHOT_ID       an existing snapshot of the image: skips upload and import
#
# How the image gets in: the file is uploaded to S3 and imported as an EBS
# snapshot (aws ec2 import-snapshot, format RAW; the account needs the
# "vmimport" service role). The released file is used byte for byte; the
# test rig (scripts/baremetal/2-make-ami.sh) instead builds on a helper
# instance and bakes a random token, so it is not what gets published. The
# AMI is registered with the rig's parameters: arm64, UEFI, ENA, gp3 root.
#
# Public AMIs: "block public access for AMIs" is on by default for new
# accounts, per region. The script checks every region first and stops if
# sharing is blocked: turning that account setting off is the owner's
# decision and is not done here.
. "$(dirname "$0")/config.sh"
[ $# -eq 1 ] || die "usage: publish-aws.sh [--dry-run] ROW"
row "$1"
has_form raw || die "row $ROW has no raw image (forms: $R_FORMS)"
dist_names; dist_version
: "${AWS_PROFILE:=default}"
: "${AWS_REGION:=us-west-2}"
: "${PUBLISH_REGIONS:=$AWS_REGION}"
: "${PREFIX:=dist}"
: "${SNAPSHOT_ID:=}"
export AWS_PROFILE AWS_REGION AWS_DEFAULT_REGION="$AWS_REGION"
[ -n "$SNAPSHOT_ID" ] || need_var BUCKET "the S3 bucket the image is uploaded to"
raw_image
need_tool aws "the AWS CLI"
AMI_NAME="$PROJECT-$ROW-v$VERSION-arm64"
KEY="$PREFIX/$RAWNAME"
STATE="$WORK/publish"
case " $PUBLISH_REGIONS " in *" $AWS_REGION "*) ;; *) PUBLISH_REGIONS="$AWS_REGION $PUBLISH_REGIONS" ;; esac
NREG=$(printf '%s\n' $PUBLISH_REGIONS | wc -l | tr -d ' ')

say "publish-aws: $AMI_NAME ($VISIBILITY), profile $AWS_PROFILE"
say ""
say "Would create:"
[ -n "$SNAPSHOT_ID" ] || say "  - S3 object s3://$BUCKET/$KEY ($GIB GiB), deleted again at the end   [one-time: S3 storage and requests]"
[ -n "$SNAPSHOT_ID" ] || say "  - 1 EBS snapshot in $AWS_REGION by import-snapshot                    [recurring: EBS snapshot storage, per GB-month]"
say "  - 1 AMI '$AMI_NAME' in each of: $PUBLISH_REGIONS"
say "    with one more EBS snapshot per further region ($NREG region(s), up to $GIB GiB each)"
say "                                                                     [recurring: EBS snapshot storage per region; an AMI itself is free]"
say "  - copy-image between regions                                        [one-time: inter-region data transfer]"
if [ "$VISIBILITY" = public ]; then
	say "  - launch permission 'all' on each AMI: any AWS account can launch it; their instances are billed to them"
fi
say "To remove: aws ec2 deregister-image and aws ec2 delete-snapshot in each region (ids are kept in $STATE/aws.tsv)."
say ""
publish_gate

# 0. is public sharing allowed in every region? (read-only)
if [ "$VISIBILITY" = public ]; then
	for R in $PUBLISH_REGIONS; do
		cap BPA aws ec2 get-image-block-public-access-state --region "$R" --query ImageBlockPublicAccessState --output text
		if [ "$BPA" = block-new-sharing ]; then
			die "region $R: block public access for AMIs is on. Nothing was created. If the owner wants public AMIs: aws ec2 disable-image-block-public-access --region $R (and enable it again afterwards)"
		fi
	done
fi

# 1. upload and import as a snapshot
if [ -z "$SNAPSHOT_ID" ]; then
	run aws s3 cp "$IMG" "s3://$BUCKET/$KEY"
	cap TASK aws ec2 import-snapshot --description "$AMI_NAME" \
		--disk-container "Description=$AMI_NAME,Format=RAW,UserBucket={S3Bucket=$BUCKET,S3Key=$KEY}" \
		--query ImportTaskId --output text
	if [ -n "$DRY_RUN" ]; then
		say "+ poll: aws ec2 describe-import-snapshot-tasks --import-task-ids <TASK>   # until completed"
		SNAPSHOT_ID="<SNAPSHOT_ID>"
	else
		i=0
		while :; do
			ST=$(aws ec2 describe-import-snapshot-tasks --import-task-ids "$TASK" \
			     --query 'ImportSnapshotTasks[0].SnapshotTaskDetail.[Status,SnapshotId]' --output text)
			case $ST in
			completed*) SNAPSHOT_ID=$(printf '%s\n' "$ST" | awk '{print $2}'); break ;;
			deleted*|deleting*) die "import task $TASK failed: $ST" ;;
			esac
			i=$((i + 1)); [ "$i" -le 240 ] || die "import task $TASK did not finish in 60 minutes"
			sleep 15
		done
	fi
	run aws s3 rm "s3://$BUCKET/$KEY"
fi

# 2. the AMI in the home region (parameters of scripts/baremetal/2-make-ami.sh)
cap AMI aws ec2 register-image --name "$AMI_NAME" --description "$PROJECT $VERSION, $R_MODEL $R_QUANT, no operating system" \
	--architecture arm64 --boot-mode uefi --ena-support --virtualization-type hvm --root-device-name /dev/xvda \
	--block-device-mappings "DeviceName=/dev/xvda,Ebs={SnapshotId=$SNAPSHOT_ID,VolumeType=gp3,DeleteOnTermination=true}" \
	--query ImageId --output text
[ -n "$DRY_RUN" ] || { mkdir -p "$STATE"; printf '%s\t%s\t%s\n' "$AWS_REGION" "$AMI" "$SNAPSHOT_ID" >> "$STATE/aws.tsv"; }

# 3. a copy per region, 4. public
for R in $PUBLISH_REGIONS; do
	if [ "$R" = "$AWS_REGION" ]; then
		RAMI=$AMI
	else
		cap RAMI aws ec2 copy-image --region "$R" --source-region "$AWS_REGION" --source-image-id "$AMI" \
			--name "$AMI_NAME" --description "$PROJECT $VERSION, $R_MODEL $R_QUANT, no operating system" \
			--query ImageId --output text
		[ -n "$DRY_RUN" ] || printf '%s\t%s\t%s\n' "$R" "$RAMI" "(snapshot of the copy)" >> "$STATE/aws.tsv"
	fi
	run aws ec2 wait image-available --region "$R" --image-ids "$RAMI"
	if [ "$VISIBILITY" = public ]; then
		run aws ec2 modify-image-attribute --region "$R" --image-id "$RAMI" --launch-permission "Add=[{Group=all}]"
	fi
	say "$R: $RAMI ($VISIBILITY)"
done
