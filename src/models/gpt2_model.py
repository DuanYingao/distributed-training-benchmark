import torch
import torch.nn as nn
from transformers import GPT2Config, GPT2LMHeadModel


def create_gpt2_model(model_size: str = "small", fp16: bool = True):
    """
    创建 GPT-2 模型
    Args:
        model_size: small (124M), medium (350M), large (774M)
        fp16: 是否使用半精度
    """
    configs = {
        "small": GPT2Config(n_layer=12, n_head=12, n_embd=768),      # 124M
        "medium": GPT2Config(n_layer=24, n_head=16, n_embd=1024),    # 350M
        "large": GPT2Config(n_layer=36, n_head=20, n_embd=1280),     # 774M
    }
    
    config = configs.get(model_size, configs["small"])
    model = GPT2LMHeadModel(config)
    
    if fp16:
        model = model.half()
    
    return model.cuda()


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def get_model_size_gb(model: nn.Module, fp16: bool = True) -> float:
    bytes_per_param = 2 if fp16 else 4
    return count_parameters(model) * bytes_per_param / 1024**3