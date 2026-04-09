# src/trainer.py
import torch
import torch.nn as nn
from tqdm import tqdm

def train_epoch(model, loader, opt, device):
    """Одна эпоха обучения"""
    model.train()
    loss_fn = nn.MSELoss()
    total_loss, count = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        pred = model(x)
        loss = loss_fn(pred, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        total_loss += loss.item() * x.size(0)
        count += x.size(0)
    return total_loss / count

def evaluate(model, loader, device):
    """Оценка на тесте"""
    model.eval()
    loss_fn = nn.MSELoss()
    total_loss, count = 0.0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            pred = model(x)
            total_loss += loss_fn(pred, y).item() * x.size(0)
            count += x.size(0)
    return total_loss / count

def run_experiment(cfg, train_ds, test_ds, seed=42, device='cpu'):
    """
    Полный цикл эксперимента: обучение + оценка.
    
    Аргументы:
        cfg: dict с ключами 'model' (nn.Module) и 'epochs' (int)
        train_ds, test_ds: torch.utils.data.TensorDataset
        seed: int, случайное зерно
        device: 'cpu' или 'cuda'
    
    Возвращает:
        best_test_loss: float, лучшая тестовая ошибка
    """
    torch.manual_seed(seed)
    if device == 'cuda' and torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    
    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=64, shuffle=True)
    test_loader = torch.utils.data.DataLoader(test_ds, batch_size=256, shuffle=False)
    
    model = cfg['model'].to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    
    best_test = float('inf')
    patience, wait = 20, 0
    
    for epoch in range(cfg['epochs']):
        train_loss = train_epoch(model, train_loader, opt, device)
        test_loss = evaluate(model, test_loader, device)
        
        if test_loss < best_test:
            best_test = test_loss
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break
                
    return best_test