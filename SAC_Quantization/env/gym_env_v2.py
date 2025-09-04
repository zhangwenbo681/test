"""
Description:   
1. 使用gym库自定义检测模块
2. 采用EPA-SORI为例
"""
import gym
from gym import spaces
import numpy as np
import torch
import copy
# from Detection.MMSE_WeJi_v2 import DetAlg
from Detection.EPA_SORI import DetAlg
from Detection.BOPS_v3 import BOP_calculate
from Pre.sort import SenAlg

class DetEnv(gym.Env):
# class DetEnv:
    def __init__(self, hyperParams, device):
        super(DetEnv, self).__init__()
        
        # Parameters Setting
        self.TestDataLen = 4096
        self.ExtDataLen = 4096
        self.TxAntNum = 8       # Number of transmitting antennas
        self.RxAntNum = 128     # Number of receiving antennas tested
        self.TestSNRdB = 17.5   # Tested value of SNR in dB
        self.ModType = 16       # Modulation type
        self.yDmin = 0          # Minimum decimal quantization width
        self.yDmax = 16         # Maximum decimal quantization width
        self.yDNum = self.yDmax-self.yDmin+1
        self.xImax = 10
        self.MaxIter = 6
        self.weight = 0.625
        self.device = torch.device("cuda" if  torch.cuda.is_available() else "cpu")
        self.beta = 0.5
        # self.device = torch.device("cuda" if ifcuda and torch.cuda.is_available() else "cpu")
        
        # Hyperparameters
        self.theta1 = 2# 1 4
        self.theta2 = 8 # 0.5 10
        self.LoS = 2    # Range of action space
        self.epsilon1 = 1e-4
        self.epsilon2 = 0.5
        for param, val in hyperParams.items():
            exec('self.' + param + '=' + str(val))
            
            
        # 基于敏感度预排序
        self.SenAlg = SenAlg(self.TestDataLen, self.TxAntNum, self.RxAntNum, self.ModType, self.MaxIter, self.TestSNRdB, self.device, self.beta)
        # sorted_vars = self.SenAlg.sort_sensitivity(self.SenAlg.best_QS)
        sorted_vars = self.SenAlg.sorted_vars
        # print('BER_FL(SenAlg): {:.5f}'.format(self.SenAlg.BER_FL))
        self.y_pre = self.SenAlg.allocate(4, 8, 16)
        print(self.y_pre)
        

        # MIMO detection
        self.DetAlg = DetAlg(self.TestDataLen, self.ExtDataLen, self.TxAntNum, self.RxAntNum, self.ModType, self.MaxIter, self.weight, self.TestSNRdB, self.device, self.beta)
        # env infomation
        self.NumVar = self.DetAlg.NumVar
        # self.learnVarNum = self.NumVar+1
        self.learnVarNum = self.NumVar
        self.QSname = self.DetAlg.QSname
        
        # Obtain the integral part bitwidth
        self.xI = self.DeterIBW()

        # Initialize the [low, up] bound
        self.yl = np.zeros(self.learnVarNum, dtype=int)
        # self.yl[-1] = self.MaxIter-2
        self.yu = self.yDmax*np.ones(self.learnVarNum, dtype=int)
        # self.yu[-1] = self.MaxIter+2
        
        

        # self.yDinit = copy.copy(self.yu)
        self.yDinit = copy.copy(self.y_pre)
        print("self.yDinit",self.yDinit)
        # self.yDinit =self.yDmax*np.ones(self.learnVarNum, dtype=int)
        # self.yDinit[-1] = self.MaxIter  # Initialize the decimal bit width
        self.yD = copy.copy(self.yDinit)

        print('-------------------- IPQ is finished! --------------------')
        print(f" xI: {self.xI} \n yl: {self.yl}, yu: {self.y_pre}")
        print(self.DetAlg.QSname)

        self.init_cost = BOP_calculate(self.RxAntNum, self.TxAntNum, self.xI, self.yD, self.MaxIter)
        self.init_BW = np.sum(self.yDinit)

        # Quantization Setting
        self.BER_FL = self.DetAlg.BER_FL
        print('BER ref: {:.5f}'.format(self.DetAlg.BER_FL))

        # 定义动作空间和观测空间（必须）
        self.state_dim = 3
        self.action_dim = 5
        self.action_space = spaces.Discrete(self.action_dim)  # 例如：3个离散动作
        self.best_reward = -np.inf
        self.best_bw = []
        
        # 初始化环境状态
        self.state = None
        self.chosenVar = None
        

    # determine the integral bitwidth
    def DeterIQ(self, samples, sam_id):
        Iw = 0
        while(True):
            Nless = len(torch.where(samples.contiguous().view(-1)<-2.**Iw)[0])
            Nlarger = len(torch.where(samples.contiguous().view(-1)>2.**Iw-1)[0])
            if Nless+Nlarger<=self.epsilon1*len(samples.contiguous().view(-1)):
                break
            else:
                Iw += 1
        return int(Iw)
    
    def DeterIBW(self):
        xI = np.zeros([self.NumVar], dtype=int)
        samples = self.DetAlg.GetQuanSample()
        for i in range(len(samples)):
            sam_data = samples[i][0]
            sam_id = self.QSname.index(samples[i][1])
            xI_temp = self.DeterIQ(sam_data, sam_id)
            xI[sam_id] = np.max([xI[sam_id], xI_temp])
        return xI
    

    def reset(self):
        """重置环境，返回初始观测"""
        # self.state = np.random.rand(4)  # 随机初始化状态
        self.reward_count = 0
        self.step_count = 0
        self.yD = copy.copy(self.yDinit)
        self.chosenVar = np.random.randint(0, self.learnVarNum)
        # self.chosenVar = 0
        self.state = np.array([self.chosenVar, self.yD[self.chosenVar], self.LoS])
        # [index, bitwidth, last action]
        return self.state
    
    def step(self, action):
        """
        执行动作，返回 (next_state, reward, done, info)
        - action: 输入动作
        """
        # episode step +1
        self.step_count += 1

        # 1. take action
        # if self.chosenVar == self.learnVarNum-1:
        #     self.yD[self.chosenVar] = np.clip(action*2, self.yl[self.chosenVar], self.yu[self.chosenVar])
        # else:
        #     self.yD[self.chosenVar] = np.clip(action*4, self.yl[self.chosenVar], self.yu[self.chosenVar])
        # self.yD[self.chosenVar] = np.clip(action*4, self.yl[self.chosenVar], self.yu[self.chosenVar])
        self.yD[self.chosenVar] = np.clip(self.yD[self.chosenVar]+(action-self.LoS), self.yl[self.chosenVar], self.yu[self.chosenVar])
        # self.yD[self.chosenVar] = np.clip(self.yD[self.chosenVar]+(action-self.LoS), self.yl[self.chosenVar], self.yu[self.chosenVar])
        # self.yD[self.chosenVar] = (self.yD[self.chosenVar]+(action-self.LoS))%(self.yu[self.chosenVar]+1)
        
        # 2. update state
        self.state = np.array([self.chosenVar, self.yD[self.chosenVar], action], dtype=int)

        # 3. 计算奖励和终止条件
        # cost = BOP_calculate(self.RxAntNum, self.TxAntNum, self.xI, self.yD, self.yD[-1])
        # avg_bits = 0.8*np.sum(self.yD)/self.init_BW + 0.2*cost/self.init_cost
        avg_bits = np.sum(self.yD)/self.init_BW
        # avg_bits = np.sum(self.yD)/(0.4*np.sum(self.yu) + 0.6*np.sum(self.yDinit))
        CorQ, CorF = self.DetAlg.TestSimilarity(self.TestSNRdB, self.TestSNRdB, self.xI, self.yD)
        
        # """ reward设计1： 多目标 """
        violation = (CorF - CorQ)/ (self.BER_FL*(2*self.TxAntNum*self.TestDataLen*self.DetAlg.bitperSym))
        # self.vio_score = max(0, 1-violation/self.epsilon2)
        # reward = self.theta2*np.exp(-self.theta1*avg_bits) + 2* self.vio_score
        
        """ reward设计2： 靠近边界奖励更大"""
        if violation > self.epsilon2:
            reward = -1
            self.margin = 0
        else :
            # self.margin = max(violation/self.epsilon2, 0)
            self.margin = violation/self.epsilon2 + 0.4
            self.margin = np.sqrt(self.margin)
            reward = self.theta2*np.exp(-self.theta1*avg_bits)*self.margin
        
        # if CorF - CorQ > self.epsilon2*self.BER_FL*(2*self.TxAntNum*self.TestDataLen*self.DetAlg.bitperSym):
        #     reward = -1
        #     self.reward_count += 1
        # else:
        #     reward = self.theta2*np.exp(-self.theta1*avg_bits)
            

        self.chosenVar = (self.chosenVar+1)%(self.learnVarNum)
        # if self.reward_count>=20 or self.step_count>=100:
        # if self.step_count >= self.learnVarNum:
        if self.step_count >= 50:
            done = True
        else:
            done = False
        # done = (self.chosenVar >= self.learnVarNum) # 如果状态超出阈值则终止  
        info = {}                           # 调试信息（可选）
        if reward > self.best_reward:
            self.best_reward = reward
            self.best_bw = self.yD.copy()
            self.average = np.sum(self.best_bw)/self.DetAlg.NumVar
        # self.best_reward = max(self.best_reward, reward)

        return self.state, reward, done, info
    
    def render(self, mode='human'):
        """可视化环境（可选）"""
        print(f"State: {self.state}")
    
    def close(self):
        """清理资源（可选）"""
        pass