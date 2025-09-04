import random
import gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.distributions import Categorical
from IPython.display import clear_output
import matplotlib.pyplot as plt
import argparse
from agent.DSAC import * # 采用离散SAC（Discrete SAC）
from env.gym_env_v2 import DetEnv # 动作直接映射为位宽，位宽选择空间为[0 4 8 12 16]

# 每隔N个回合数绘制reward曲线
def plot(rewards):
    clear_output(True)
    plt.figure(figsize=(20,5))
    plt.plot(rewards)
    plt.xlabel('Episode')
    plt.ylabel('Reward')
    plt.savefig('sac_MMSEWeJi.png')
    # plt.show()

GPU = True
device_idx = 0
if GPU:
    device = torch.device("cuda:" + str(device_idx) if torch.cuda.is_available() else "cpu")
else:
    device = torch.device("cpu")
print(device)

# 参数设置 （暂时只使用train 未使用test）
parser = argparse.ArgumentParser(description='Train or test neural net motor controller.')
parser.add_argument('--train', dest='train', action='store_true', default=True)
parser.add_argument('--test', dest='test', action='store_true', default=False)
args = parser.parse_args()

replay_buffer_size = 1e6
replay_buffer = ReplayBuffer(replay_buffer_size)

# choose env
hyperparameters = {
                'TestDataLen': 4096,
                
                'ExtDataLen': 4096,
                'TxAntNum': 8,
                'RxAntNum': 128,
                'TestSNRdB': 17,
                'ModType': 16,
                'LoS': 2,
                'MaxIter': 12
                }
# Create environments.
env = DetEnv(hyperparameters, device)
state_dim = env.state_dim
action_dim = env.action_dim

# hyper-parameters for RL training
max_episodes  = 1000
max_steps = 200
frame_idx   = 0
batch_size  = 64
min_episodes = 100
update_itr = 1
AUTO_ENTROPY=True
DETERMINISTIC=False
hidden_dim = 64
rewards     = []
model_path = './model/MMSE_WeJi' # 模型参数存放路径
target_entropy = -1.*action_dim
# target_entropy = 0.98 * -np.log(1 / action_dim)

sac_trainer=SAC_Trainer(replay_buffer, state_dim, action_dim, hidden_dim, device)

if __name__ == '__main__':
    if args.train:
        # training loop
        for eps in range(max_episodes):
            state =  env.reset()
            episode_reward = 0
            
            for step in range(max_steps):
                action = sac_trainer.policy_net.get_action(state, deterministic = DETERMINISTIC)
                next_state, reward, done, _ = env.step(action)
                # env.render()       
                    
                replay_buffer.push(state, action, reward, next_state, done)
                
                state = next_state
                episode_reward += reward
                frame_idx += 1
                
                
                if len(replay_buffer) > min_episodes: # 满足条件时才能训练agent
                    for i in range(update_itr):
                        _=sac_trainer.update(batch_size, reward_scale=1., auto_entropy=AUTO_ENTROPY, target_entropy=target_entropy)

                if done:
                    break

            if eps % 20 == 0 and eps>0: # plot and model saving interval
                # plot(rewards)
                np.save('rewards', rewards)
                sac_trainer.save_model(model_path)
            print(f'Episode: {eps} | Episode Reward: {episode_reward:.2f} | Episode Length: {step} | BestRew: {env.best_reward:.2f} | BW: {env.best_bw} | avg_bits: {env.average:.2f} | margin: {env.margin:.2f}' )
            rewards.append(episode_reward)
        plot(rewards)
        # sac_trainer.save_model(model_path)
        # print(f'Episode: {eps} | Episode Reward: {episode_reward:.2f} | Episode Length: {step} | BestRew: {env.best_reward:.2f} | BW: {env.best_bw}' )
        # rewards.append(episode_reward)
        sac_trainer.save_model(model_path)

    if args.test:
        sac_trainer.load_model(model_path)
        for eps in range(10):
            state, _ =  env.reset()
            episode_reward = 0

            for step in range(max_steps):
                action = sac_trainer.policy_net.get_action(state, deterministic = DETERMINISTIC)
                next_state, reward, done, _, _ = env.step(action)
                env.render()   


                episode_reward += reward
                state=next_state

            print('Episode: ', eps, '| Episode Reward: ', episode_reward)

