import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import cvxpy as cp
from env import V2GEnv

def run_milp_agent(num_episodes=50, horizon=144):
    print(f'Loading V2G Environment for milp Validation ({num_episodes} episodes, {horizon}-step optimal horizon)...')
    env = V2GEnv(os.path.join(os.path.dirname(__file__), '../data/mdp_observation_matrix_val.csv'))
    
    # Seed the environment so we evaluate identically challenging days as the RL agent
    np.random.seed(42)
    env.reset(seed=42)
    
    all_soc_history = []
    all_power_actions = []
    
    total_revenues = []
    total_costs = []
    total_penalties = []
    total_profits = []
    
    reference_prices = []
    
    for ep in range(num_episodes):
        obs, _ = env.reset()
        
        soc_history = [env.internal_soc]
        power_actions = []
        prices = []
        
        ep_revenue = 0.0
        ep_cost = 0.0
        ep_penalty = 0.0
        
        for step_idx in range(144):
            # 1. RECEDING HORIZON OPTIMIZATION (Mathematical Upper Bound)
            actual_horizon = min(horizon, len(env.df) - env.current_step - 1)
            
            u = cp.Variable(actual_horizon)
            S = cp.Variable(actual_horizon + 1)
            
            # Slacks to guarantee LP solves even if a completely doomed start is generated
            stranded_slack = cp.Variable(actual_horizon, nonneg=True)
            empty_slack = cp.Variable(actual_horizon + 1, nonneg=True)
            
            # Future Data Windows
            prices_future = env.df.iloc[env.current_step : env.current_step + actual_horizon]['Price'].values
            E_req_future = env.df.iloc[env.current_step : env.current_step + actual_horizon]['Energy_Required'].values
            loc_future = env.df.iloc[env.current_step : env.current_step + actual_horizon]['Location'].values
            
            # Maximize arbitrage revenue minus slack penalties 
            revenue = -cp.multiply(u, prices_future / 100.0) * 4.0
            objective = cp.Maximize(cp.sum(revenue) - cp.sum(stranded_slack)*1000.0 - cp.sum(empty_slack)*1000.0)
            
            constraints = [
                S[0] == env.internal_soc,
                u >= -1.0,
                u <= 1.0,
                S <= 100.0,
                S + empty_slack >= 0.0
            ]
            
            for t in range(actual_horizon):
                constraints.append(S[t+1] == S[t] + u[t] * 5.0 - E_req_future[t])
                if loc_future[t] == 'Driving':
                    constraints.append(u[t] == 0)
                constraints.append(S[t] + stranded_slack[t] >= E_req_future[t])
                
            prob = cp.Problem(objective, constraints)
            
            try:
                prob.solve()
                if prob.status not in ["optimal", "optimal_inaccurate"]:
                    action = 4 # Fallback to idle
                else:
                    best_u = u.value[0]
                    # Map continuous [-1, 1] back to discrete agent action indices [0, 8]
                    action = int(round(best_u * 4.0 + 4.0))
                    action = np.clip(action, 0, 8)
            except Exception as e:
                print(f"Solver Exception: {e}")
                action = 4
                
            # 2. Step the original Environment physics
            current_row = env.df.iloc[env.current_step]
            price = current_row['Price']
            last_soc = env.internal_soc
            
            obs, reward, terminated, truncated, info = env.step(action)
            actual_p_v2g = info['actual_p_v2g']
            
            energy_kwh = abs(actual_p_v2g) * 4.0
            price_per_kwh = price / 100.0
            
            if actual_p_v2g < 0:
                ep_revenue += energy_kwh * price_per_kwh
            elif actual_p_v2g > 0:
                ep_cost += energy_kwh * price_per_kwh
                
            if last_soc < current_row['Energy_Required']:
                ep_penalty += 80.0
                
            soc_history.append(info['soc'])
            power_actions.append(actual_p_v2g)
            prices.append(price)
            
            if terminated:
                break
                
        # Zero-pad if episode ends early
        while len(soc_history) < 145:
            soc_history.append(0.0)
        while len(power_actions) < 144:
            power_actions.append(0.0)
            
        all_soc_history.append(soc_history[:-1]) # length 144
        all_power_actions.append(power_actions)
        
        total_revenues.append(ep_revenue)
        total_costs.append(ep_cost)
        total_penalties.append(ep_penalty)
        total_profits.append(ep_revenue - ep_cost - ep_penalty)
        
        if ep == 0:
            reference_prices = prices
            
    print('\n' + '=' * 45)
    print(f'   milp STATISTICAL ANALYSIS ({num_episodes} DAYS)')
    print('   Theoretical Absolute Mathematical Bound')
    print('=' * 45)
    print(f'Average Daily Revenue:     ${np.mean(total_revenues):6.2f} ± ${np.std(total_revenues):6.2f}')
    print(f'Average Daily Cost:        ${np.mean(total_costs):6.2f} ± ${np.std(total_costs):6.2f}')
    print(f'Average Daily Penalties:  -${np.mean(total_penalties):6.2f} ± ${np.std(total_penalties):6.2f}')
    print('-' * 45)
    print(f'AVG NET PROFIT/DAY:        ${np.mean(total_profits):6.2f} ± ${np.std(total_profits):6.2f}')
    print('=' * 45 + '\n')
    
    # Calculate confidence bands
    soc_mat = np.array(all_soc_history)
    soc_mean = np.mean(soc_mat, axis=0)
    soc_std = np.std(soc_mat, axis=0)
    
    power_mat = np.array(all_power_actions)
    power_mean = np.mean(power_mat, axis=0)
    power_std = np.std(power_mat, axis=0)
    
    steps = np.arange(144)
    
    fig, axs = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    
    # SOC Band Chart (Orange for milp)
    axs[0].plot(steps, soc_mean, label='milp Mean SOC (%)', color='#ff7f0e', linewidth=2)
    axs[0].fill_between(steps, np.clip(soc_mean - soc_std, 0, 100), np.clip(soc_mean + soc_std, 0, 100), color='#ff7f0e', alpha=0.3, label='SOC ±1 Std Dev')
    axs[0].axhline(100, color='r', linestyle=':', alpha=0.5)
    axs[0].axhline(0, color='r', linestyle=':', alpha=0.5)
    axs[0].fill_between(steps, 0, 20, color='r', alpha=0.1, label='Critical Battery Danger')
    axs[0].set_ylabel('SOC (%)')
    axs[0].set_title(f'milp Optimal Battery Strategy ({num_episodes} Random Days)')
    axs[0].grid(True, alpha=0.3)
    axs[0].legend(loc='upper right')
    
    # Power Action Band Chart
    axs[1].plot(steps, power_mean, label='milp Mean Action', color='black', linewidth=1.5)
    axs[1].fill_between(steps, np.clip(power_mean - power_std, -1.0, 1.0), np.clip(power_mean + power_std, -1.0, 1.0), color='grey', alpha=0.3, label='Action Variance')
    axs[1].axhline(0, color='r', linewidth=1)
    axs[1].set_ylabel('Requested Power')
    axs[1].set_title('milp Power Execution (Negative = V2G, Positive = Grid-To-Vehicle)')
    axs[1].grid(True, axis='y', alpha=0.3)
    axs[1].legend(loc='upper right')
    
    # Prices (Reference plot)
    axs[2].step(np.arange(len(reference_prices)), reference_prices, where='post', color='#9467bd', linewidth=2, label='Representative Energy Price Curve')
    axs[2].set_ylabel('Price (cents/kWh)')
    axs[2].set_xlabel('Time Steps (1 step = 10 minutes)')
    axs[2].set_title('Typical Diurnal Utility Pricing')
    axs[2].grid(True, alpha=0.3)
    axs[2].legend(loc='upper right')
    
    plt.tight_layout()
    plot_path = os.path.join(os.path.dirname(__file__), '../outputs/milp_validation_results.png')
    plt.savefig(plot_path, dpi=300)
    print(f"milp Validation band graph saved as '{plot_path}'")

if __name__ == '__main__':
    run_milp_agent(num_episodes=50)
