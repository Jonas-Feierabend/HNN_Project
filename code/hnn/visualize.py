# Vergleich: echtes Pendel vs. Baseline-MLP vs. HNN
# Erzeugt visualization.png mit Phasenraum, Winkel ueber Zeit, Energie ueber Zeit und Lernkurven.

import numpy as np
import torch
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

from hnn import HNN, MLP
from data import dynamics_fn, hamiltonian_fn

# ---------------- Einstellungen ----------------
Y0 = np.array([1.0, 1.0])     # Startzustand [q, p], liegt im Bereich der Trainingsdaten
T_END = 20                    # Trainingstrajektorien waren nur 3 s lang, hier also stark extrapoliert
N_POINTS = 2000
HIDDEN_DIM = 200
GAMMA = 0.1
SUFFIX = "_friction" if GAMMA > 0 else ""
# -----------------------------------------------



def model_dynamics(model):
    """Macht aus dem Netz eine Funktion f(t, y), die solve_ivp integrieren kann."""
    def f(t, y):
        x = torch.tensor(y, dtype=torch.float32).reshape(1, 2).requires_grad_(True)
        dx = model.time_derivative(x)
        return dx.detach().numpy().reshape(-1)
    return f


def integrate(f):
    t_eval = np.linspace(0, T_END, N_POINTS)
    sol = solve_ivp(f, [0, T_END], Y0, t_eval=t_eval, rtol=1e-9, atol=1e-9)
    return sol.t, sol.y            # sol.y hat Form (2, N): Zeile 0 = q, Zeile 1 = p


def true_energy(traj):
    """Echte Energie des Pendels entlang einer (vorhergesagten) Trajektorie."""
    return np.array([hamiltonian_fn(traj[:, i]).item() for i in range(traj.shape[1])])


def load_model(name, baseline=False, friction=False):
    output_dim = 2 if baseline else 1
    nn_model = MLP(2, HIDDEN_DIM, output_dim, "tanh")
    model = HNN(2, differentiable_model=nn_model, baseline=baseline, friction=friction)
    model.load_state_dict(torch.load(f"{name}{SUFFIX}.pt"))
    model.eval()
    return model

hnn = load_model("hnn")
dhnn = load_model("dhnn", friction=True)
base = load_model("baseline", baseline=True)

# Trajektorien berechnen (gleicher Integrator fuer alle drei, damit der Vergleich fair ist)
t, traj_true = integrate(lambda t, y: dynamics_fn(t, y, GAMMA))
_, traj_base = integrate(model_dynamics(base))
_, traj_hnn = integrate(model_dynamics(hnn))
_, traj_dhnn = integrate(model_dynamics(dhnn))

E_dhnn = true_energy(traj_dhnn)
E_true = true_energy(traj_true)
E_base = true_energy(traj_base)
E_hnn = true_energy(traj_hnn)

print(f"Energie am Start:          {E_true[0]:.4f}")
print(f"Energie am Ende (echt):    {E_true[-1]:.4f}")
print(f"Energie am Ende (Baseline):{E_base[-1]:.4f}  (Abweichung {E_base[-1] - E_true[-1]:+.4f})")
print(f"Energie am Ende (HNN):     {E_hnn[-1]:.4f}  (Abweichung {E_hnn[-1] - E_true[-1]:+.4f})")
print(f"Energie am Ende (HNN+Reibung):{E_dhnn[-1]:.4f}  (Abweichung {E_dhnn[-1] - E_true[-1]:+.4f})")
print(f"gelerntes gamma: {dhnn.gamma.item():.4f}  (echt: {GAMMA})")
# ---------------- Plot ----------------
colors = {"Echt": "black", "Baseline (MLP)": "tab:red", "HNN": "tab:blue", "HNN + Reibung": "tab:green"}
trajs = {"Echt": traj_true, "Baseline (MLP)": traj_base, "HNN": traj_hnn, "HNN + Reibung": traj_dhnn}
energies = {"Echt": E_true, "Baseline (MLP)": E_base, "HNN": E_hnn, "HNN + Reibung": E_dhnn}

fig, axes = plt.subplots(2, 2, figsize=(12, 9))

# 1) Phasenraum
ax = axes[0, 0]
for name, tr in trajs.items():
    ls = "--" if name == "Echt" else "-"
    ax.plot(tr[0], tr[1], ls, color=colors[name], label=name, lw=1.2)
ax.plot(*Y0, "ko", ms=5)
ax.set_xlabel("q (Winkel)")
ax.set_ylabel("p (Impuls)")
ax.set_title("Phasenraum")
ax.set_aspect("equal", adjustable="datalim")
ax.legend()

# 2) Winkel ueber Zeit
ax = axes[0, 1]
for name, tr in trajs.items():
    ls = "--" if name == "Echt" else "-"
    ax.plot(t, tr[0], ls, color=colors[name], label=name, lw=1)
ax.axvspan(0, 3, color="grey", alpha=0.15, label="Länge der Trainingstrajektorien")
ax.set_xlabel("Zeit")
ax.set_ylabel("q (Winkel)")
ax.set_title("Winkel über die Zeit")
ax.legend(fontsize=8)

# 3) Energie ueber Zeit
ax = axes[1, 0]
for name, E in energies.items():
    ls = "--" if name == "Echt" else "-"
    ax.plot(t, E, ls, color=colors[name], label=name)
ax.set_xlabel("Zeit")
ax.set_ylabel("Echte Energie H")
ax.set_title("Energie entlang der Vorhersage")
ax.legend()

# 4) Lernkurven
ax = axes[1, 1]
for name, fname, c in [("Baseline (MLP)", f"baseline{SUFFIX}_stats.pt", "tab:red"),
                       ("HNN", f"hnn{SUFFIX}_stats.pt", "tab:blue"), 
                        ("HNN + Reibung", f"dhnn{SUFFIX}_stats.pt", "tab:green")]:
    stats = torch.load(fname)
    ax.plot(stats["train_loss"], color=c, label=f"{name} train")
    ax.plot(stats["test_loss"], color=c, ls="--", label=f"{name} test")
ax.set_yscale("log")
ax.set_xlabel("Trainingsschritt")
ax.set_ylabel("L2-Loss auf dq/dt, dp/dt")
ax.set_title("Lernkurven")
ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig(f"visualization{SUFFIX}.png", dpi=200)
print(f"gespeichert: visualization{SUFFIX}.png")
plt.show()
