#!/usr/bin/env bash
# Create the L4 VM. Run it on your own machine (Git Bash works). This starts billing.
#   scripts/gcp_create_vm.sh            create
#   scripts/gcp_create_vm.sh --print    only print the command for the first zone
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/gcp_env.sh

# Safety net: Google stops the VM after this long, even if the eval script died. Counted from each start.
MAX_RUN_DURATION="${MAX_RUN_DURATION:-16h}"
# pytorch-latest-gpu no longer exists. This image has the NVIDIA driver; vm_setup.sh installs torch per environment.
IMAGE_FAMILY="${IMAGE_FAMILY:-common-cu129-ubuntu-2404-nvidia-580}"

create_cmd() {
    cmd=(gcloud compute instances create "$VM_NAME"
        --project="$PROJECT_ID"
        --zone="$1"
        --machine-type=g2-standard-8
        --accelerator=type=nvidia-l4,count=1
        --maintenance-policy=TERMINATE
        --image-family="$IMAGE_FAMILY"
        --image-project=deeplearning-platform-release
        --boot-disk-size=150GB
        --boot-disk-type=pd-balanced
        --metadata=install-nvidia-driver=True
        --scopes=storage-rw
        --max-run-duration="$MAX_RUN_DURATION"
        --instance-termination-action=STOP)
}

if [ "${1:-}" = "--print" ]; then
    create_cmd "${ZONES%% *}"
    printf '%q ' "${cmd[@]}"; echo
    exit 0
fi
[ $# -eq 0 ] || die "unknown option $1"

existing=$(gcloud compute instances list --project="$PROJECT_ID" --filter="name=$VM_NAME" --format='value(zone.basename(),status)')
[ -z "$existing" ] || die "$VM_NAME already exists ($existing). Start it, or delete it first."

err=$(mktemp); trap 'rm -f "$err"' EXIT
for zone in $ZONES; do
    log "Creating $VM_NAME in $zone"
    create_cmd "$zone"
    if "${cmd[@]}" 2> >(tee "$err" >&2); then
        echo
        echo "VM ready in $zone. It stops by itself after $MAX_RUN_DURATION. In the other commands use:"
        echo "  export ZONE=$zone"
        echo "Connect (allow a minute for SSH to come up):"
        echo "  gcloud compute ssh $VM_NAME --project=$PROJECT_ID --zone=$zone"
        exit 0
    fi
    sleep 1  # let tee finish writing
    # Another zone only helps when this one is out of GPUs; quota or permission errors would repeat.
    grep -qiE 'RESOURCE_POOL_EXHAUSTED|does not have enough resources|resource_availability|stockout' "$err" \
        || die "creation failed for a reason other than GPU availability (see above)"
    log "No L4 available in $zone"
done
die "no zone in ZONES had an L4 available; try again later or set ZONES"
