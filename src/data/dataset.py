import torch
from torch.utils.data import Dataset, DataLoader


class SyntheticDataset(Dataset):
    """合成数据集，避免下载真实数据"""
    
    def __init__(self, num_samples=1000, seq_len=512, vocab_size=50257, seed=42):
        self.num_samples = num_samples
        self.seq_len = seq_len
        self.vocab_size = vocab_size
        torch.manual_seed(seed)
    
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        input_ids = torch.randint(0, self.vocab_size, (self.seq_len,))
        labels = input_ids.clone()
        return {"input_ids": input_ids, "labels": labels}


def get_dataloader(batch_size: int, seq_len: int = 512, num_samples: int = 200, 
                   num_workers: int = 0, pin_memory: bool = True):
    dataset = SyntheticDataset(num_samples=num_samples, seq_len=seq_len)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    )