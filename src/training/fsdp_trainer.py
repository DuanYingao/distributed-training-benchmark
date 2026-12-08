import os
import functools
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.fsdp import (
    FullyShardedDataParallel as FSDP,
    ShardingStrategy,
    CPUOffload
)
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from transformers.models.gpt2.modeling_gpt2 import GPT2Block
from typing import Optional

from ..models.gpt2_model import create_gpt2_model
from ..data.dataset import get_dataloader
from ..profiling.metrics_collector import MetricsCollector


def setup_distributed(rank: int, world_size: int, master_port: str = "12356"):
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = master_port
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)


def cleanup_distributed():
    if dist.is_initialized():
        dist.destroy_process_group()


def train_fsdp(rank: int, world_size: int, model_size: str = "small",
               batch_size: int = 8, steps: int = 20, 
               sharding: str = "full", cpu_offload: bool = False,
               save_path: Optional[str] = None):
    """FSDP 训练"""
    
    setup_distributed(rank, world_size)
    
    # 创建模型
    model = create_gpt2_model(model_size)
    
    # 自动包装策略
    auto_wrap_policy = functools.partial(
        transformer_auto_wrap_policy,
        transformer_layer_cls={GPT2Block},
    )
    
    # 选择分片策略
    if sharding == "full":
        strategy = ShardingStrategy.FULL_SHARD  # 类似 ZeRO-3
    elif sharding == "grad":
        strategy = ShardingStrategy.SHARD_GRAD_OP  # 类似 ZeRO-2
    else:
        strategy = ShardingStrategy.NO_SHARD  # 类似 DDP
    
    # 初始化 FSDP
    model = FSDP(
        model,
        sharding_strategy=strategy,
        auto_wrap_policy=auto_wrap_policy,
        cpu_offload=CPUOffload(offload_params=cpu_offload) if cpu_offload else None,
        device_id=torch.cuda.current_device(),
        limit_all_gathers=True,
    )
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    dataloader = get_dataloader(batch_size)
    
    strategy_name = f"FSDP-{sharding.capitalize()}"
    collector = MetricsCollector(rank=rank, strategy=strategy_name)
    
    model.train()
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
            optimizer.zero_grad()
            outputs = model(input_ids=input_ids, labels=labels)
            loss = outputs.loss
            loss.backward()
            optimizer.step()
            return {"loss": loss.item()}
        
        result, step_time, comm_time = collector.profile_step(step_fn, use_profiler=(rank == 0))
        
        if rank == 0 and step % 5 == 0:
            print(f"[{strategy_name}] Step {step}: loss={result['loss']:.4f}, "
                  f"time={step_time:.1f}ms, comm={comm_time:.1f}ms")
    
    if rank == 0 and save_path:
        collector.save(save_path)
    
    cleanup_distributed()


def run_fsdp(world_size: int = 2, model_size: str = "small", batch_size: int = 8,
             steps: int = 20, sharding: str = "full", cpu_offload: bool = False,
             output_dir: str = "results/raw"):
    """启动 FSDP 训练"""
    os.makedirs(output_dir, exist_ok=True)
    
    suffix = f"fsdp_{sharding}" + ("_offload" if cpu_offload else "")
    save_path = os.path.join(output_dir, f"{suffix}_metrics.json")
    
    mp.spawn(
        train_fsdp,
        args=(world_size, model_size, batch_size, steps, sharding, cpu_offload, save_path),
        nprocs=world_size,
        join=True
    )
    
    print(f"FSDP ({sharding}) training completed. Metrics saved to {save_path}")