# run_experiments.py
import os
import argparse
import pandas as pd
import numpy as np
import torch
from torch.utils.data import TensorDataset

from src.data import generate_invariant_dataset, generate_equivariant_dataset
from src.models import FullyConvInvariant, FullyConvEquivariant, SimpleCNN, MLP
from src.trainer import run_experiment
from tqdm import tqdm

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--size', type=int, default=32, help='Image spatial size')
    parser.add_argument('--samples', type=int, default=4000, help='Total dataset size')
    parser.add_argument('--seeds', type=int, default=5, help='Number of random seeds')
    parser.add_argument('--device', type=str, default='cpu')
    args = parser.parse_args()
    
    os.makedirs('results', exist_ok=True)
    records = []
    
    print("=== Базовое сравнение ===")
    X_train, y_train = generate_invariant_dataset(args.samples//2, args.size, args.size, 'mean', seed=0)
    X_test, y_test   = generate_invariant_dataset(args.samples//2, args.size, args.size, 'mean', seed=1)

    def make_fcnn(): 
        return FullyConvInvariant(1, channels=4, kernel=3, depth=6, act='relu', pool='avg', padding_mode='zeros')
    def make_mlp():  
        return MLP(1*args.size*args.size, width=256, depth=3)
    def make_cnn():  
        return SimpleCNN(1, hidden=32, depth=3)

    configs_base = [
        {'name': 'FCNN(r=4,k=3,d=6)', 'make_model': make_fcnn, 'epochs': 50},
        {'name': 'MLP(w=256,d=3)',    'make_model': make_mlp,  'epochs': 50},
        {'name': 'CNN(стандарт)',     'make_model': make_cnn,  'epochs': 50},
    ]

    for cfg in configs_base:
        losses = []
        for seed in range(args.seeds):
            torch.manual_seed(seed)
            model = cfg['make_model']()
            train_ds = TensorDataset(X_train, y_train)
            test_ds = TensorDataset(X_test, y_test)
            loss = run_experiment({'model': model, 'epochs': cfg['epochs']}, 
                                 train_ds, test_ds, seed, args.device)
            losses.append(loss)
        records.append({'task': 'base', 'config': cfg['name'], 
                       'loss': float(np.mean(losses)), 'std': float(np.std(losses))})
        print(f"{cfg['name']}: {np.mean(losses):.5f} ± {np.std(losses):.5f}")

    print("\n=== Ошибка vs Глубина ===")
    for depth in [2, 4, 6, 8, 10, 12]:
        losses = []
        for seed in range(3):
            torch.manual_seed(seed)
            m = FullyConvInvariant(1, channels=4, kernel=3, depth=depth, 
                                  act='relu', pool='avg', padding_mode='zeros')
            train_ds = TensorDataset(X_train, y_train)
            test_ds = TensorDataset(X_test, y_test)
            loss = run_experiment({'model': m, 'epochs': 60}, 
                                 train_ds, test_ds, seed, args.device)
            losses.append(loss)
        records.append({'task': 'depth', 'depth': depth, 
                       'loss': float(np.mean(losses)), 'std': float(np.std(losses))})
        print(f"Depth {depth}: {np.mean(losses):.5f} ± {np.std(losses):.5f}")

    print("\n=== Абляции ===")
    ablation_grid = [
        {'r':4, 'k':3, 'pool':'avg', 'act':'relu', 'pad':'zeros'},   # база
        {'r':1, 'k':3, 'pool':'avg', 'act':'relu', 'pad':'zeros'},   # узкая
        {'r':4, 'k':1, 'pool':'avg', 'act':'relu', 'pad':'zeros'},   # мин. ядро
        {'r':4, 'k':3, 'pool':'avg', 'act':'leaky', 'pad':'zeros'},  # LeakyReLU
        {'r':4, 'k':3, 'pool':'avg', 'act':'relu', 'pad':'circular'},# periodic padding
    ]
    for ab in ablation_grid:
        losses = []
        for seed in range(3):
            torch.manual_seed(seed)
            m = FullyConvInvariant(1, ab['r'], ab['k'], depth=6, 
                                  act=ab['act'], pool=ab['pool'], padding_mode=ab['pad'])
            train_ds = TensorDataset(X_train, y_train)
            test_ds = TensorDataset(X_test, y_test)
            loss = run_experiment({'model': m, 'epochs': 60}, 
                                 train_ds, test_ds, seed, args.device)
            losses.append(loss)
        tag = f"r{ab['r']}_k{ab['k']}_{ab['act']}_{ab['pool']}_{ab['pad']}"
        records.append({'task': 'ablation', 'config': tag, 
                       'loss': float(np.mean(losses)), 'std': float(np.std(losses))})
        print(f"{tag}: {np.mean(losses):.5f} ± {np.std(losses):.5f}")

    df = pd.DataFrame(records)
    df.to_csv('results/experiments.csv', index=False)
    print("\n✅ Результаты сохранены в results/experiments.csv")

if __name__ == '__main__':
    main()