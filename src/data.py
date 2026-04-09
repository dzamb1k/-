import torch
import numpy as np
from torch.utils.data import TensorDataset, DataLoader

def generate_invariant_dataset(N, H, W, functional='mean', noise_std=0.0, seed=42):
    rng = np.random.RandomState(seed)
    X = rng.rand(N, 1, H, W).astype(np.float32)
    X_t = torch.from_numpy(X)
    
    if functional == 'mean':
        y_t = X_t.mean(dim=(2, 3)).squeeze(1)
    elif functional == 'radial_moment':
        gy, gx = torch.meshgrid(torch.linspace(-1, 1, H), torch.linspace(-1, 1, W), indexing='ij')
        r2 = gx**2 + gy**2
        y_t = torch.tensor([(x[0] * r2).sum() / (H*W) for x in X_t])
    else:
        raise ValueError(f"Unknown functional: {functional}")
        
    if noise_std > 0:
        X_t += torch.randn_like(X_t) * noise_std
        
    return X_t, y_t

def generate_equivariant_dataset(N, H, W, target_type='laplacian', seed=42):
    rng = np.random.RandomState(seed)
    X = rng.rand(N, 1, H, W).astype(np.float32)
    X_t = torch.from_numpy(X)
    
    if target_type == 'laplacian':
        kernel = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=torch.float32).view(1,1,3,3)
        # circular padding for strict equivariance
        Y_t = torch.nn.functional.conv2d(X_t, kernel, padding_mode='circular', padding=1)
    elif target_type == 'identity':
        Y_t = X_t.clone()
    else:
        raise ValueError
        
    return X_t, Y_t

def get_dataloader(dataset, batch_size=64, shuffle=True):
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, pin_memory=True)