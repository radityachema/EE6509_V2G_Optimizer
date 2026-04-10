import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import DQN
from env import V2GEnv

def generate_band_validation_report(num_episodes=50):
    print(f'Loading Validation Environment and Model for {num_episodes} daily simulations...')
    env = V2GEnv(os.path.join(os.path.dirname(__file__), '../data/mdp_observation_matrix_val.csv'))
    
    try:
        model = DQN.load(os.path.join(os.path.dirname(__file__), '../models/v2g_optimization_model'))
    except Exception as e:
        print(f"Error loading model: {e}")
        return
        
    all_soc_history = []
    all_power_actions = []
    
    total_revenues = []
    total_costs = []
    total_penalties = []
    total_profits = []
    
    # We will grab a common price trace just for visual reference on the 3rd graph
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
            action, _ = model.predict(obs, deterministic=True)
            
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
                
        # Zero-pad if episode ends early to maintain matrix sizing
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
    print(f'         STATISTICAL ANALYSIS ({num_episodes} DAYS)')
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
    
    # SOC Band Chart
    axs[0].plot(steps, soc_mean, label='Mean SOC (%)', color='#1f77b4', linewidth=2)
    axs[0].fill_between(steps, np.clip(soc_mean - soc_std, 0, 100), np.clip(soc_mean + soc_std, 0, 100), color='#1f77b4', alpha=0.3, label='SOC ±1 Std Dev')
    axs[0].axhline(100, color='r', linestyle=':', alpha=0.5)
    axs[0].axhline(0, color='r', linestyle=':', alpha=0.5)
    axs[0].fill_between(steps, 0, 20, color='r', alpha=0.1, label='Critical Battery Danger')
    axs[0].set_ylabel('SOC (%)')
    axs[0].set_title(f'Aggregate Battery Strategy ({num_episodes} Random Days)')
    axs[0].grid(True, alpha=0.3)
    axs[0].legend(loc='upper right')
    
    # Power Action Band Chart
    axs[1].plot(steps, power_mean, label='Mean Agent Action', color='black', linewidth=1.5)
    axs[1].fill_between(steps, np.clip(power_mean - power_std, -1.0, 1.0), np.clip(power_mean + power_std, -1.0, 1.0), color='grey', alpha=0.3, label='Action Variance')
    axs[1].axhline(0, color='r', linewidth=1)
    axs[1].set_ylabel('Requested Power')
    axs[1].set_title('Agent Execution Confidence (Negative = V2G, Positive = Grid-To-Vehicle)')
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
    plot_path = os.path.join(os.path.dirname(__file__), '../outputs/v2g_validation_results.png')
    plt.savefig(plot_path, dpi=300)
    print(f"Validation band graph saved as '{plot_path}'")

if __name__ == '__main__':
    generate_band_validation_report(num_episodes=50)