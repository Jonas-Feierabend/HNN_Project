# Hamiltonian Neural Networks | 2019
# Sam Greydanus, Misko Dzamba, Jason Yosinski
# Training fuer HNN und Baseline-MLP auf dem Pendel

import torch

from hnn import HNN, MLP
from data import get_dataset


def L2_loss(u, v):
    return (u - v).pow(2).mean()


def train(baseline=False, hidden_dim=200, nonlinearity="tanh",
          learn_rate=1e-3, total_steps=2000, seed=0, gamma=0, friction=False):
    torch.manual_seed(seed)

    input_dim = 2                                   # [q, p]
    output_dim = input_dim if baseline else 1       # Baseline: dq/dt, dp/dt  |  HNN: Energie H

    nn_model = MLP(input_dim, hidden_dim, output_dim, nonlinearity)
    model = HNN(input_dim, differentiable_model=nn_model, baseline=baseline, friction=friction)
    optim = torch.optim.Adam(model.parameters(), learn_rate, weight_decay=1e-4)

    # Daten
    data = get_dataset(seed=seed, gamma=gamma, samples=10)
    x = torch.tensor(data['x'], requires_grad=True, dtype=torch.float32)
    test_x = torch.tensor(data['test_x'], requires_grad=True, dtype=torch.float32)
    dxdt = torch.tensor(data['dx'], dtype=torch.float32)
    test_dxdt = torch.tensor(data['test_dx'], dtype=torch.float32)

    # Trainingsschleife
    stats = {'train_loss': [], 'test_loss': []}
    for step in range(total_steps + 1):
        dxdt_hat = model.time_derivative(x)
        loss = L2_loss(dxdt, dxdt_hat)
        loss.backward()
        optim.step()
        optim.zero_grad()

        test_dxdt_hat = model.time_derivative(test_x)
        test_loss = L2_loss(test_dxdt, test_dxdt_hat)

        stats['train_loss'].append(loss.item())
        stats['test_loss'].append(test_loss.item())
        if step % 200 == 0:
            print(f"step {step}, train {loss.item():.4e}, test {test_loss.item():.4e}")

    return model, stats


if __name__ == "__main__":
    GAMMA=0.1
    suffix = "_friction" if GAMMA > 0 else ""

    for name, baseline, friction in [("hnn", False, False),
                                        ("dhnn", False, True),
                                        ("baseline", True, False)]:
        name = name + suffix      
        print(f"\n=== Training {name} ===")
        model, stats = train(baseline=baseline, gamma=GAMMA, friction=friction)
        torch.save(model.state_dict(), f"{name}.pt")
        torch.save(stats, f"{name}_stats.pt")
        print(f"gespeichert: {name}.pt")
        if friction:
            print(f"gelerntes gamma: {model.gamma.item():.4f}  (echt: {GAMMA})")
