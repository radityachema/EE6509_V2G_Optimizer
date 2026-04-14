# Vehicle-to-Grid (V2G) Battery Optimization via DQN

This repository contains an advanced Reinforcement Learning (RL) agent trained to optimize the charging and discharging of an Electric Vehicle (EV) battery in a dynamic Vehicle-to-Grid (V2G) market. It includes benchmark architectures for a Receding Horizon Optimization (MPC) and a Global Absolute Optimization (Oracle LP).

The core objective is to maximize daily net profit by exploiting Time-of-Use (ToU) utility spot-prices (selling power to the grid during peaks, buying during valleys) without stranding the driver.

## Problem Formulation

The optimization engine models a continuous V2G arbitrage problem constrained by physical EV driving parameters.

- Objective Function: Maximize Arbitrage Revenue. Given vector u (charging/discharging current limits bounded between [-1.0, 1.0]) and external grid price $p(t)$, $$maximize sum(-u(t) * p(t) * dt)$$ while strictly avoiding and penalizing stranded battery conditions.
- Physical Battery Dynamics: The battery State of Charge S(t) must obey continuous transition physics: $S(t+1) = S(t) + u(t) * 5.0 - E(t)$, where $E(t)$ represents the external deterministic required commute energy.
- Bounding Constraints: S(t) must be bounded strictly between 0% and 100%. If the EV is isolated remotely ("Driving"), $u(t)$ is logically clamped to 0. 

## Benchmark Solutions

The problem is solved using three comparative algorithms to establish formal mathematical bounds:

1. Model-Free Deep Q-Network (RL Agent): Operates blindly to the global price vector layout, learning standard timeline mapping using local aggregate State-of-Charge indicators. Uses predictive foresight into the single next immediate commute block to prevent hard stranding via soft reward shaping constraints.
2. Receding Horizon MPC (Day-Ahead Algorithm): Solves a continuously receding local Linear Program using a finite horizon of 24 future steps. Represents standard industrial operation where standard power prices are provided exactly 24-hours Day-Ahead.
3. Global Mathematical Oracle (MILP Limit Bound): Executes an unbounded (144-step global) mathematical Linear Program. It achieves the absolute theoretical physical efficiency ceiling by solving the entire day's sequence concurrently.

## Architecture Structure

```text
EE6509_V2G/
├── src/ 
│   ├── env.py            # Central Gymnasium Environment physics and reward shaping
│   ├── train.py          # Stable-Baselines3 DQN instantiation and training loop
│   ├── validate.py       # Monte Carlo statistical banding for the RL agent
│   ├── mpc.py            # Receding Horizon MPC solver (24-step local oracle)
│   ├── MILP.py           # Global Absolute LP Oracle (144-step simultaneous execution)
│   └── data_clean.py     # Data interpolation bridging driving telemetry with price grids
├── data/                 # Ignored by git - Raw telemetry CSVs
├── models/               # Saved network weights (.zip)
└── outputs/              # Validation PNG plots and TensorBoard run logs
```

## Installation & Requirements

The engine relies on `stable-baselines3` for the DQN architecture, `gymnasium` for the environment framework, and `cvxpy` for the linear programming comparisons.

```bash
pip install stable-baselines3 gymnasium pandas numpy matplotlib cvxpy
```

## Usage

1. Train the Agent
Starts the 500,000 timestep `MlpPolicy` training loop with heavy exploration and saves the converged Neural Network to `models/v2g_optimization_model.zip`.
```bash
python3 src/train.py
```

2. Validate Statistical Efficacy
Loads the saved model and runs 50 independent chronological simulations to generate confidence banding for the neural network.
```bash
python3 src/validate.py
```

3. Benchmark Mathematical Boundaries
Runs the Model Predictive Control and Global Oracle mathematical algorithms to generate comparative theoretical upper limits for the physical bounds.
```bash
python3 src/mpc.py
python3 src/MILP.py
```
