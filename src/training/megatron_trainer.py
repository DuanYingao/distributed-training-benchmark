import os
import torch
import torch.nn as nn
import torch.distributed as dist
import torch.multiprocessing as mp
from typing import Optional

from ..profiling.metrics_collector import MetricsCollector


class ParallelLinear(nn.Module):
    """简单的列并行 Linear（模拟 Megatron TP）"""
    
    def __init__(self, in_features: int, out_features: int, rank: int, world_size: int):
        super().__init__()
        self.rank = rank
        self.world_size = world_size
        self.out_features_per_partition = out_features // world_size
        self.linear = nn.Linear(in_features, self.out_features_per_partition).cuda()
    
    def forward(self, x):
        output_local = self.linear(x)
        output = output_local.clone()
        dist.all_reduce(output, op=dist.ReduceOp.SUM)
        return output


def setup_distributed(rank: int, world_size: int, master_port: str = "12357"):
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = master_port
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)


def cleanup_distributed():
    if dist.is_initialized():
        dist.destroy_process_group()


def train_tp(rank: int, world_size: int, tp_size: int = 2,
             steps: int = 20, batch_size: int = 8,
             save_path: Optional[str] = None):
    """手动 TP 训练（用于验证通信瓶颈）"""
    
    setup_distributed(rank, world_size)
    
    # 创建 12 层 ParallelLinear（模拟 GPT-2 small）
    model = nn.Sequential(*[
        ParallelLinear(768, 768, rank, world_size) for _ in range(12)
    ])
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    
    collector = MetricsCollector(rank=rank, strategy=f"TP={tp_size}")
    
    for step in range(steps):
        x = torch.randn(batch_size, 512, 768).cuda()
        
        def step_fn():
            optimizer.zero_grad()
            h = x
            for layer in model:
                h = layer(h)
            loss = h.mean()
            loss.backward()
            optimizer.step()
            return {"loss": loss.item()}
        
        result, step_time, comm_time = collector.profile_step(step_fn, use_profiler=(rank == 0))
        
        if rank == 0 and step % 5 == 0:
            print(f"[TP={tp_size}] Step {step}: loss={result['loss']:.4f}, "
                  f"time={step_time:.1f}ms, comm={comm_time:.1f}ms")
    
    if rank == 0 and save_path:
        collector.save(save_path)
    
    cleanup_distributed()


def run_megatron_tp(world_size: int = 2, tp_size: int = 2, batch_size: int = 8,
                    steps: int = 20, output_dir: str = "results/raw"):
    """启动手动 TP 训练"""
    os.makedirs(output_dir, exist_ok=True)
    save_path = os.path.join(output_dir, f"tp{tp_size}_metrics.json")
    
    mp.spawn(
        train_tp,
        args=(world_size, tp_size, steps, batch_size, save_path),
        nprocs=world_size,
        join=True
    )
    
    print(f"Megatron TP={tp_size} simulation completed. Metrics saved to {save_path}")