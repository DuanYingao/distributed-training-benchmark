import os
import json
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from typing import Optional

from ..models.gpt2_model import create_gpt2_model
from ..data.dataset import get_dataloader
from ..profiling.metrics_collector import MetricsCollector


def setup_distributed(rank: int, world_size: int, master_port: str = "12355"):
    """初始化分布式环境"""
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = master_port
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)


def cleanup_distributed():
    if dist.is_initialized():
        dist.destroy_process_group()


def train_ddp(rank: int, world_size: int, model_size: str = "small", 
              batch_size: int = 8, steps: int = 20, save_path: Optional[str] = None):
    """DDP 训练主函数"""
    
    setup_distributed(rank, world_size)
    
    # 创建模型
    model = create_gpt2_model(model_size)
    model = DDP(model, device_ids=[rank])
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    dataloader = get_dataloader(batch_size)
    
    # 初始化指标收集器
    collector = MetricsCollector(rank=rank, strategy="DDP")
    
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
            print(f"[DDP] Step {step}: loss={result['loss']:.4f}, "
                  f"time={step_time:.1f}ms, comm={comm_time:.1f}ms")
    
    if rank == 0 and save_path:
        collector.save(save_path)
    
    cleanup_distributed()


def run_ddp(world_size: int = 2, model_size: str = "small", batch_size: int = 8, 
            steps: int = 20, output_dir: str = "results/raw"):
    """启动 DDP 训练的入口函数"""
    os.makedirs(output_dir, exist_ok=True)
    save_path = os.path.join(output_dir, "ddp_metrics.json")
    
    mp.spawn(
        train_ddp,
        args=(world_size, model_size, batch_size, steps, save_path),
        nprocs=world_size,
        join=True
    )
    
    print(f"DDP training completed. Metrics saved to {save_path}")