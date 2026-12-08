#!/bin/bash
TP=${1:-2}
python -m src.training.megatron_trainer --tp $TP