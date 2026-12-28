
import torch
import torch.nn as nn


def choose_nonlinearity(name):
    if name == 'tanh':
        return torch.tanh
    if name == 'softplus':
        return nn.functional.softplus
    if name == 'sigmoid':
        return torch.sigmoid
    raise ValueError(f"Unbekannte Aktivierung: {name}")


class MLP(nn.Module):

    def __init__(self, input_dim, hidden_dim, output_dim, nonlinearity='tanh'):
        super().__init__()
        self.linear1 = nn.Linear(input_dim, hidden_dim)
        self.linear2 = nn.Linear(hidden_dim, hidden_dim)
        self.linear3 = nn.Linear(hidden_dim, output_dim, bias=False)
        for layer in [self.linear1, self.linear2, self.linear3]:
            nn.init.orthogonal_(layer.weight)
        self.nonlinearity = choose_nonlinearity(nonlinearity)

    def forward(self, x):
        h = self.nonlinearity(self.linear1(x))
        h = self.nonlinearity(self.linear2(h))
        return self.linear3(h)


class HNN(nn.Module):

    def __init__(self, input_dim, differentiable_model, baseline=False):
        super().__init__()
        assert input_dim % 2 == 0, "Eingabe muss aus q und p bestehen"
        self.input_dim = input_dim
        self.model = differentiable_model


    def energy(self, x):
        return self.model(x).squeeze(-1)

    def time_derivative(self, x):
        """ret [dq/dt, dp/dt] für jeden Zustand x = [q, p] zurueck."""


        if not x.requires_grad:
            x = x.requires_grad_(True)

        H = self.energy(x)

        dH = torch.autograd.grad(H.sum(), x, create_graph=True)[0]

        n = self.input_dim // 2
        dHdq, dHdp = dH[:, :n], dH[:, n:]
        dqdt = dHdp       # Hamilton-Gleichung 1
        dpdt = -dHdq      # Hamilton-Gleichung 2
        return torch.cat([dqdt, dpdt], dim=-1)

    def forward(self, x):
        return self.time_derivative(x)

