from stable_baselines3 import DQN
from env import V2GEnv
import os

env = V2GEnv(os.path.join(os.path.dirname(__file__), '../data/mdp_observation_matrix_train.csv'))

model = DQN('MlpPolicy', env, verbose=1, learning_rate=0.001, buffer_size=100000, learning_starts=10000, batch_size=128, tau=0.005, gamma=0.995, exploration_fraction=0.5, tensorboard_log=os.path.join(os.path.dirname(__file__), '../outputs/v2g_logs/'))
print('Starting training... This will take a little longer but learn correctly.')

model.learn(total_timesteps=500000)
model.save(os.path.join(os.path.dirname(__file__), '../models/v2g_optimization_model'))
print('Model saved as v2g_optimization_model.zip')

(obs, _) = env.reset()
for _ in range(20):
    (action, _states) = model.predict(obs, deterministic=True)
    (obs, reward, terminated, truncated, info) = env.step(action)
    print(f"Agent Action: {action} | New SOC: {info['soc']:.2f} | Reward: {reward:.4f}")
    if terminated:
        break