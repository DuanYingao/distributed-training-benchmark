#!/bin/bash
set -e

echo "=========================================="
echo "Distributed Training Benchmark Suite"
echo "=========================================="

# 创建结果目录
mkdir -p results/raw results/figures

# 运行实验
echo "[1/8] Running DDP..."
python -m src.training.ddp_trainer

echo "[2/8] Running ZeRO-1..."
python -m src.training.deepspeed_trainer --stage 1

echo "[3/8] Running ZeRO-2..."
python -m src.training.deepspeed_trainer --stage 2

echo "[4/8] Running ZeRO-3..."
python -m src.training.deepspeed_trainer --stage 3

echo "[5/8] Running ZeRO-3 with Offload..."
python -m src.training.deepspeed_trainer --stage 3 --offload

echo "[6/8] Running FSDP-Full..."
python -m src.training.fsdp_trainer --sharding full

echo "[7/8] Running FSDP-Grad..."
python -m src.training.fsdp_trainer --sharding grad

echo "[8/8] Running Megatron TP=2..."
python -m src.training.megatron_trainer

echo "=========================================="
echo "All experiments completed!"
echo "Results saved to results/raw/"
echo "Run: python -m src.profiling.visualizer"
echo "=========================================="