# Vehicle-to-Grid (V2G) Battery Optimization via DQN

This repository contains an advanced Reinforcement Learning (RL) agent trained to optimize the charging and discharging of an Electric Vehicle (EV) battery in a dynamic Vehicle-to-Grid (V2G) market. 

The core objective is to maximize daily net profit by exploiting Time-of-Use (ToU) utility spot-prices (selling power to the grid during peaks, buying during valleys) **without stranding the driver**. 

Unlike basic arbitrage bots, this agent utilizes **Predictive Foresight** to protect upcoming commutes and is evaluated using statistical Monte Carlo band charting.

## 🚀 Key Features
* **Predictive Foresight State-Space:** The environment's observation matrix computes a look-ahead function that aggregates the total battery depletion of upcoming multi-hour commutes. This forces the agent to internalize a hard boundary for required energy.
* **Realistic Market Economics:** Evaluates true cent/kWh capacities. A standard 80kWh battery is balanced against realistic utility volatility (up to $1.50/kWh peak pricing) and real-world failure costs (e.g., an $80 penalty equivalent to calling a tow truck if the battery is stranded).
* **Statistical Band Validation:** Rather than deterministic single-day traces, the validation engine simulates 50 randomized chronological daily traces from an isolated test dataset to generate **Confidence Bands (Mean ± 1 StdDev)** for Agent SOC strategies, Action variance, and Net Profit output.

## 📂 Architecture

```text
EE6509_V2G/
├── src/ 
│   ├── env.py            # Central Gymnasium Environment physics and reward shaping
│   ├── train.py          # Stable-Baselines3 DQN instantiation and training loop
│   ├── validate.py       # Monte Carlo statistical confidence banding and matplotlib generation
│   └── data_clean.py     # Data interpolation bridging driving telemetry with PG&E Grid Pricing
├── data/                 # Ignored by git - Insert raw telemetry CSVs here
├── models/               # Saved network weights (.zip)
└── outputs/              # Validation PNG plots and TensorBoard run logs
```

## ⚙️ Installation & Requirements
The engine relies on `stable-baselines3` for the DQN architecture and `gymnasium` for the environment framework.

```bash
pip install stable-baselines3 gymnasium pandas numpy matplotlib
```

## 🛠️ Usage

**1. Train the Agent**
Starts the 500,000 timestep `MlpPolicy` training loop with heavy exploration and saves the converged Neural Network to `models/v2g_optimization_model.zip`.
```bash
python3 src/train.py
```

**2. Validate Statistical Efficacy**
Loads the saved model and runs 50 independent chronological simulations. Evaluates the policy variance visually and computes the average daily net profit explicitly considering stranded battery penalties.
```bash
python3 src/validate.py
```
