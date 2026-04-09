import torch
import torch.nn as nn

def _get_act(name):
    if name == 'relu': return nn.ReLU()
    if name == 'leaky': return nn.LeakyReLU(0.1)
    raise ValueError

class FullyConvInvariant(nn.Module):
    """FCNN для скалярных инвариантных функционалов (без полносвязных слоёв до пулинга)"""
    def __init__(self, in_ch=1, channels=2, kernel=3, depth=4, act='relu', pool='avg', padding_mode='zeros'):
        super().__init__()
        self.act = _get_act(act)
        self.layers = nn.ModuleList()
        for i in range(depth):
            c_in = in_ch if i == 0 else channels
            self.layers.append(nn.Conv2d(c_in, channels, kernel, padding='same', padding_mode=padding_mode))
        
        self.pool = nn.AdaptiveAvgPool2d(1) if pool == 'avg' else nn.AdaptiveMaxPool2d(1)
        # Строго говоря, линейный слой 1x1 эквивалентен свёртке, сохраняя FCNN-дух
        self.head = nn.Conv2d(channels, 1, kernel_size=1)

    def forward(self, x):
        h = x
        for layer in self.layers:
            h = self.act(layer(h))
        h = self.pool(h)
        return self.head(h).flatten(1).squeeze(-1)

class FullyConvEquivariant(nn.Module):
    """FCNN для эквивариантных отображений (вход/выход одинаковой размерности)"""
    def __init__(self, in_ch=1, channels=2, kernel=3, depth=4, act='relu', padding_mode='zeros'):
        super().__init__()
        self.act = _get_act(act)
        self.layers = nn.ModuleList()
        for i in range(depth):
            c_in = in_ch if i == 0 else channels
            self.layers.append(nn.Conv2d(c_in, channels, kernel, padding='same', padding_mode=padding_mode))
        self.out_conv = nn.Conv2d(channels, in_ch, 1)

    def forward(self, x):
        h = x
        for layer in self.layers:
            h = self.act(layer(h))
        return self.out_conv(h)

class SimpleCNN(nn.Module):
    def __init__(self, in_ch=1, hidden=32, depth=3):
        super().__init__()
        self.depth = depth
        # Первый слой: in_ch -> hidden
        self.conv_first = nn.Conv2d(in_ch, hidden, 3, padding=1)
        # Последующие слои: hidden -> hidden
        self.conv_rest = nn.ModuleList([
            nn.Conv2d(hidden, hidden, 3, padding=1) 
            for _ in range(depth - 1)
        ])
        self.fc = nn.Sequential(
            nn.Linear(hidden * 4 * 4, 64), 
            nn.ReLU(),
            nn.Linear(64, 1)
        )
        self.act = nn.ReLU()
        self.pool = nn.AdaptiveAvgPool2d(4)

    def forward(self, x):
        h = self.act(self.conv_first(x))
        for conv in self.conv_rest:
            h = self.act(conv(h))
        return self.fc(self.pool(h).flatten(1)).squeeze(-1)

class MLP(nn.Module):
    def __init__(self, in_dim, width=256, depth=3):
        super().__init__()
        layers = [nn.Linear(in_dim, width), nn.ReLU()]
        for _ in range(depth-2):
            layers += [nn.Linear(width, width), nn.ReLU()]
        layers.append(nn.Linear(width, 1))
        self.net = nn.Sequential(*layers)
    def forward(self, x):
        return self.net(x.flatten(1)).squeeze(-1)