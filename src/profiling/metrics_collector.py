import json
import time
import torch
from typing import Dict, List, Optional
from dataclasses import dataclass, asdict


class MetricsCollector:
    """统一的分布式训练指标收集器"""
    
    def __init__(self, rank: int = 0, strategy: str = "unknown"):
        self.rank = rank
        self.strategy = strategy
        self.metrics = {
            "step_times": [],
            "peak_mem_allocated": [],  # GB
            "peak_mem_reserved": [],   # GB
            "comm_times": [],          # ms
            "comm_bytes": [],          # bytes
            "compute_times": [],       # ms
            "losses": [],
        }
        self._comm_ops = ["all_reduce", "all_gather", "reduce_scatter", "broadcast", "reduce"]
        
    def reset_memory_stats(self):
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.empty_cache()
    
    def get_memory_stats(self) -> Dict[str, float]:
        if not torch.cuda.is_available():
            return {"allocated": 0, "reserved": 0}
        return {
            "allocated": torch.cuda.max_memory_allocated() / 1024**3,
            "reserved": torch.cuda.max_memory_reserved() / 1024**3,
        }
    
    def profile_step(self, step_fn, use_profiler: bool = True):
        """执行一步并收集指标"""
        self.reset_memory_stats()
        
        if use_profiler and self.rank == 0:
            from torch.profiler import profile, ProfilerActivity
            
            with profile(
                activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                record_shapes=True,
                profile_memory=True,
            ) as prof:
                start = time.time()
                result = step_fn()
                torch.cuda.synchronize()
                step_time = (time.time() - start) * 1000
            
            # 分析通信
            comm_time = 0
            comm_bytes = 0
            for evt in prof.key_averages():
                if any(op in evt.key for op in self._comm_ops):
                    comm_time += evt.self_device_time_total
                    # 估算通信量
                    if hasattr(evt, 'input_shapes') and evt.input_shapes:
                        for shape in evt.input_shapes:
                            if shape:
                                numel = 1
                                for s in shape:
                                    numel *= s
                                comm_bytes += numel * 2  # fp16
            
            mem = self.get_memory_stats()
            self.metrics["step_times"].append(step_time)
            self.metrics["comm_times"].append(comm_time)
            self.metrics["comm_bytes"].append(comm_bytes)
            self.metrics["peak_mem_allocated"].append(mem["allocated"])
            self.metrics["peak_mem_reserved"].append(mem["reserved"])
            self.metrics["compute_times"].append(step_time - comm_time)
            
            if isinstance(result, dict) and "loss" in result:
                self.metrics["losses"].append(result["loss"])
            
            return result, step_time, comm_time
        else:
            start = time.time()
            result = step_fn()
            torch.cuda.synchronize()
            step_time = (time.time() - start) * 1000
            
            mem = self.get_memory_stats()
            self.metrics["step_times"].append(step_time)
            self.metrics["peak_mem_allocated"].append(mem["allocated"])
            self.metrics["peak_mem_reserved"].append(mem["reserved"])
            
            return result, step_time, 0
    
    def get_summary(self) -> Dict:
        import numpy as np
        
        def safe_avg(lst):
            return float(np.mean(lst)) if lst else 0.0
        
        def safe_max(lst):
            return float(max(lst)) if lst else 0.0
        
        avg_step = safe_avg(self.metrics["step_times"])
        avg_comm = safe_avg(self.metrics["comm_times"])
        
        return {
            "strategy": self.strategy,
            "avg_step_time_ms": avg_step,
            "avg_throughput_steps_s": 1000 / avg_step if avg_step > 0 else 0,
            "avg_comm_time_ms": avg_comm,
            "avg_comm_ratio": avg_comm / avg_step if avg_step > 0 else 0,
            "avg_comm_bandwidth_gbps": (safe_avg(self.metrics["comm_bytes"]) / 1024**3) / (avg_comm / 1000) if avg_comm > 0 else 0,
            "peak_mem_allocated_gb": safe_max(self.metrics["peak_mem_allocated"]),
            "peak_mem_reserved_gb": safe_max(self.metrics["peak_mem_reserved"]),
            "avg_loss": safe_avg(self.metrics["losses"]),
        }
    
    def save(self, path: str):
        data = {
            "metrics": self.metrics,
            "summary": self.get_summary()
        }
        with open(path, 'w') as f:
            json.dump(data, f, indent=2)
        print(f"Metrics saved to {path}")