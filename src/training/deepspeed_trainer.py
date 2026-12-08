import os
import json
import torch
import torch.distributed as dist
import deepspeed
from typing import Optional, Dict

from ..models.gpt2_model import create_gpt2_model
from ..data.dataset import get_dataloader
from ..profiling.metrics_collector import MetricsCollector


def get_deepspeed_config(stage: int, offload: bool = False, batch_size: int = 8) -> Dict:
    """生成 DeepSpeed 配置"""
    config = {
        "train_micro_batch_size_per_gpu": batch_size,
        "gradient_accumulation_steps": 1,
        "optimizer": {
            "type": "AdamW",
            "params": {"lr": 1e-4, "betas": [0.9, 0.95], "weight_decay": 0.01}
        },
        "fp16": {"enabled": True},
        "zero_optimization": {
            "stage": stage,
            "allgather_partitions": True,
            "reduce_scatter": True,
            "overlap_comm": True,
            "contiguous_gradients": True,
        },
        "communication": {
            "overlap_grad_reduce": True,
            "overlap_param_gather": True,
        },
        "wall_clock_breakdown": True,
    }
    
    if offload and stage == 3:
        config["zero_optimization"]["offload_optimizer"] = {"device": "cpu"}
        config["zero_optimization"]["offload_param"] = {"device": "cpu"}
    
    return config


def train_deepspeed(stage: int, model_size: str = "small", batch_size: int = 8, 
                    steps: int = 20, offload: bool = False, 
                    save_path: Optional[str] = None):
    """DeepSpeed ZeRO 训练"""
    
    # 初始化分布式
    deepspeed.init_distributed(dist_backend="nccl")
    rank = dist.get_rank()
    
    # 创建模型和数据
    model = create_gpt2_model(model_size)
    dataloader = get_dataloader(batch_size)
    
    # 生成配置
    ds_config = get_deepspeed_config(stage, offload, batch_size)
    
    # 初始化 DeepSpeed
    model_engine, optimizer, _, _ = deepspeed.initialize(
        model=model,
        model_parameters=model.parameters(),
        config=ds_config
    )
    
    strategy_name = f"ZeRO-{stage}" + ("-Offload" if offload else "")
    collector = MetricsCollector(rank=rank, strategy=strategy_name)
    
    data_iter = iter(dataloader)
    
    for step in range(steps):
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(dataloader)
            batch = next(data_iter)
        
        input_ids = batch["input_ids"].cuda()
        labels = batch["labels"].cuda()
        
        def step_fn():
            outputs = model_engine(input_ids=input_ids, labels=labels)
            loss = outputs.loss
            model_engine.backward(loss)
            model_engine.step()
            return {"loss": loss.item()}
        
        result, step_time, comm_time = collector.profile_step(step_fn, use_profiler=(rank == 0))
        
        if rank == 0 and step % 5 == 0:
            print(f"[{strategy_name}] Step {step}: loss={result['loss']:.4f}, "
                  f"time={step_time:.1f}ms, comm={comm_time:.1f}ms")
    
    if rank == 0 and save_path:
        collector.save(save_path)
    
    dist.destroy_process_group()


def run_deepspeed(stage: int = 1, world_size: int = 2, model_size: str = "small",
                  batch_size: int = 8, steps: int = 20, offload: bool = False,
                  output_dir: str = "results/raw"):
    """启动 DeepSpeed 训练"""
    os.makedirs(output_dir, exist_ok=True)
    
    suffix = f"zero{stage}" + ("_offload" if offload else "")
    save_path = os.path.join(output_dir, f"{suffix}_metrics.json")
    
    # DeepSpeed 使用 torchrun 或 deepspeed 启动
    torch.distributed.run(
        train_deepspeed,
        args=(stage, model_size, batch_size, steps, offload, save_path),
        nprocs=world_size,
        join=True
    )
    
    print(f"DeepSpeed ZeRO-{stage} training completed. Metrics saved to {save_path}")