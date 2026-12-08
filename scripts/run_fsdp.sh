#!/bin/bash
SHARDING=${1:-full}
python -m src.training.fsdp_trainer --sharding $SHARDING