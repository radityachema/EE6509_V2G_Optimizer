import os
import gymnasium as gym
from gymnasium import spaces
import pandas as pd
import numpy as np

class V2GEnv(gym.Env):

    def __init__(self, data_path):
        super(V2GEnv, self).__init__()
        self.df = pd.read_csv(data_path)
        self.df['datetime'] = pd.to_datetime(self.df['datetime'])
        self.action_space = spaces.Discrete(9)
        low = np.array([0, 0, 0, 0, 0, 0, 0], dtype=np.float32)
        high = np.array([1, 1, 1, 1, 1, 5, 1], dtype=np.float32)
        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)
        self.loc_map = {'Driving': 0, 'Home': 1, 'Public': 2}
        self.current_step = 0
        self.internal_soc = 0.0

    def _get_obs(self):
        row = self.df.iloc[self.current_step]
        future_req = 0.0
        lookahead = min(48, len(self.df) - self.current_step - 1)
        found_trip = False
        for i in range(1, lookahead):
            loc = self.df.iloc[self.current_step + i]['Location']
            if loc == 'Driving':
                found_trip = True
                future_req += self.df.iloc[self.current_step + i]['Energy_Required']
            elif found_trip and loc != 'Driving':
                break
        return np.array([row['datetime'].hour / 24.0, self.loc_map[row['Location']] / 2.0, self.internal_soc / 100.0, row['Energy_Required'] / 100.0, row['Grid_Signal'], row['Price'] / 200.0, future_req / 100.0], dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = self.np_random.integers(0, len(self.df) - 144)
        self.start_step = self.current_step
        self.internal_soc = float(self.df.iloc[self.current_step]['SOC'])
        obs = self._get_obs()
        first_trip_req = obs[6] * 100.0
        if self.internal_soc < first_trip_req:
            self.internal_soc = first_trip_req + 10.0
        self.initial_soc_of_the_day = self.internal_soc
        return (self._get_obs(), {})

    def step(self, action_idx):
        p_v2g = (action_idx - 4) / 4.0
        current_row = self.df.iloc[self.current_step]
        actual_p_v2g = p_v2g
        if actual_p_v2g < 0:
            if self.internal_soc <= 0:
                actual_p_v2g = 0.0
            elif self.internal_soc < abs(actual_p_v2g * 5.0):
                actual_p_v2g = -(self.internal_soc / 5.0)
        if current_row['Location'] == 'Driving':
            actual_p_v2g = 0.0
        old_soc = self.internal_soc
        self.internal_soc += actual_p_v2g * 5.0 - current_row['Energy_Required']
        self.internal_soc = np.clip(self.internal_soc, 0, 100)
        hour = current_row['datetime'].hour
        price = current_row['Price']
        energy_kwh = abs(actual_p_v2g) * 4.0
        price_per_kwh = price / 100.0
        revenue = -actual_p_v2g * 4.0 * price_per_kwh
        incentive = 0.5 if current_row['Grid_Signal'] == 1 and actual_p_v2g < 0 else 0.0
        penalty = 80.0 if old_soc < current_row['Energy_Required'] else 0.0
        soc_penalty = 0.0
        target_soc = 60.0
        if self.internal_soc < target_soc:
            soc_penalty = (target_soc - self.internal_soc) * 0.05
        reward = revenue + incentive - penalty - soc_penalty
        self.current_step += 1
        terminated = False
        if self.current_step - self.start_step >= 144 or self.current_step >= len(self.df) - 1:
            terminated = True
            if self.internal_soc >= self.initial_soc_of_the_day:
                reward += 2.0
            else:
                reward -= 2.0
        return (self._get_obs(), reward, terminated, False, {'soc': self.internal_soc, 'actual_p_v2g': actual_p_v2g})