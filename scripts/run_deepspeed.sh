#!/bin/bash
STAGE=${1:-1}
OFFLOAD=${2:-""}

if [ "$OFFLOAD" == "offload" ]; then
    python -m src.training.deepspeed_trainer --stage $STAGE --offload
else
    python -m src.training.deepspeed_trainer --stage $STAGE
fi