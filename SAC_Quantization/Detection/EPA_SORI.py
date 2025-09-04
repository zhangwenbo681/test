import torch
import math
import numpy as np
import scipy.io as scio
from Detection.kron_channel import KronChannel

class DetAlg:
    def __init__(self, TestDataLen, ExtDataLen, TxAntNum, RxAntNum, ModType, MaxIter, weight, TestSNRdB, device, beta):
        self.device = device
        self.TestDataLen = TestDataLen
        self.ExtDataLen = ExtDataLen
        self.TxAntNum = TxAntNum
        self.RxAntNum = RxAntNum
        self.ModType = ModType
        self.TestSNRdB = TestSNRdB
        # self.SNRthres = 0.1
        self.SNRthres = 0
        self.Tmax = 20
        self.MaxIter = MaxIter
        self.weight = weight
        self.beta = beta

        # # Constellation Setting
        # if self.ModType==2:
        #     self.Model = '4QAM'
        #     self.Cons = torch.tensor([-1., 1.], device=self.device)
        #     self.bitCons = torch.tensor([[0], [1]], device=self.device)
        #     self.bitcoeff = torch.tensor([2, 1], device=self.device).unsqueeze(-1)
        # elif self.ModType==4:
        #     self.Model = '16QAM'
        #     self.Cons = torch.tensor([-3., -1., 1., 3.], device=self.device)
        #     self.bitCons = torch.tensor([[0, 0], [0, 1], [1, 0], [1, 1]], device=self.device)
        # elif self.ModType==8:
        #     self.Model = '64QAM'
        #     self.Cons = torch.tensor([-7., -5., -3., -1., 1., 3., 5., 7.], device=self.device)
        #     self.bitCons = torch.tensor([[0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1],
        #                                 [1, 0, 0], [1, 0, 1], [1, 1, 0], [1, 1, 1]], device=self.device)
        # elif self.ModType==16:
        #     self.Model = '256QAM'
        #     self.Cons = torch.tensor([-15., -13., -11., -9., -7., -5., -3., -1., 1., 3., 5., 7., 9., 11., 13., 15.], device=self.device)
        #     self.bitCons = torch.tensor(
        #         [[0, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0], [0, 0, 1, 1], [0, 1, 0, 0], [0, 1, 0, 1], [0, 1, 1, 0], [0, 1, 1, 1],
        #          [1, 0, 0, 0], [1, 0, 0, 1], [1, 0, 1, 0], [1, 0, 1, 1], [1, 1, 0, 0], [1, 1, 0, 1], [1, 1, 1, 0],
        #          [1, 1, 1, 1]], device=self.device)
        
        if self.ModType == 2:
            self.Model = '4QAM'
            self.Cons = torch.tensor([-1., 1.], device=self.device)
            self.bitCons = torch.tensor([[0], [1]], device=self.device)
            self.bitperSym = 1
            
        elif self.ModType == 4:
            self.Model = '16QAM'
            self.Cons = torch.tensor([-1., -3., 1., 3.], device=self.device)
            self.bitCons = torch.tensor([[0, 0], [0, 1], [1, 0], [1, 1]], device=self.device)
            self.bitperSym = 2
            
        elif self.ModType == 8:
            self.Model = '64QAM'
            self.Cons = torch.tensor([-3, -1, -5, -7, 3, 1, 5, 7], dtype=torch.float32, device=self.device)
            self.bitCons = torch.tensor([[0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1],
                                    [1, 0, 0], [1, 0, 1], [1, 1, 0], [1, 1, 1]], device=self.device)
            self.bitperSym = 3
            
        elif self.ModType == 16:
            self.Model = '256QAM'
            self.Cons = torch.tensor([-5, -7, -3, -1, -11, -9, -13, -15, 
                                    5, 7, 3, 1, 11, 9, 13, 15], dtype=torch.float32, device=self.device)
            self.bitCons = torch.tensor([[0, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0], [0, 0, 1, 1],
                                    [0, 1, 0, 0], [0, 1, 0, 1], [0, 1, 1, 0], [0, 1, 1, 1],
                                    [1, 0, 0, 0], [1, 0, 0, 1], [1, 0, 1, 0], [1, 0, 1, 1],
                                    [1, 1, 0, 0], [1, 1, 0, 1], [1, 1, 1, 0], [1, 1, 1, 1]], device=self.device)
            self.bitperSym = 4
            
        self.Es = torch.sum(self.Cons**2)/self.ModType*2

        self.Cons = 1/torch.sqrt(self.Es)*self.Cons
        self.Es = 0.5*torch.ones([1], device=device)
        # self.bitperSym = math.log2(self.ModType)
        
        # Calculate the BER of FP32
        self.x_set, self.HMat, RxSymbol_noAWGN, self.xbit = self.GenerateTransmitter()
        # _, _, self.xbit_EPA,_ = self.GenerateReceiver(RxSymbol_noAWGN, self.HMat, self.TestSNRdB, self.TestSNRdB)
        # comp = torch.where(self.xbit_EPA==self.xbit)
        # self.CorF = len(comp[0])
        # self.BER_FL = 1-self.CorF/(2*self.TxAntNum*self.TestDataLen*self.bitperSym)
        
        # Generate test data with 0.5 dB loss
        # self.y_set, self.Nv_set, _ = self.GenerateReceiver(RxSymbol_noAWGN, self.HMat, self.TestSNRdB, self.TestSNRdB)
        self.y_set, self.Nv_set, error, self.CorF = self.GenerateReceiver(RxSymbol_noAWGN, self.HMat, self.TestSNRdB, self.TestSNRdB)
        self.BER_FL = error
        
        self.QS = []
        self.QSname = ['H', 'y', 'HTH', 'HTy', 'Nv', 'W_sub','sigma2', 'inter', 'mu_curr', 'mu_next', 't2', 'eta_hat', 't' ]
        self.NumVar = len(self.QSname)
        
    def update_QS(self, QS):
        self.QS = QS
    
    def fix_array(self, x, IPB, FPB):

        PFL = float(1 << FPB)
        MFL = 1 / PFL
        MIN = -float(1 << IPB)
        MAX = -MIN - MFL

        output = torch.clip(x, MIN, MAX)
        output = torch.round(output*PFL)*MFL

        return output
    
    def GenerateTransmitter(self):
        # Generate real and image part of data sequence
        TxDataSyms = torch.randint(0, self.ModType, size=(self.TestDataLen, 2*self.TxAntNum, 1), device=self.device)
        mod_symbol = self.Cons[TxDataSyms]
        xbit = self.bitCons[TxDataSyms]
        
        # Generate channel matrix (Rayleigh channel)
        Hc = (torch.randn(self.TestDataLen, self.RxAntNum, self.TxAntNum, device=self.device) 
             + 1j * torch.randn(self.TestDataLen, self.RxAntNum, self.TxAntNum, device=self.device)) * np.sqrt(1/2)
        # Hc =  KronChannel(self.TestDataLen, self.TxAntNum, self.RxAntNum, self.TSratio, self.RSratio, self.device)
        
        # Transform complex channel matrix to real
        HMat = torch.cat((torch.cat((torch.real(Hc), -torch.imag(Hc)), -1),
                         torch.cat((torch.imag(Hc), torch.real(Hc)), -1)), -2).float()
        
        # Data send via the channels without AWGN
        RxSymbol_noAWGN = torch.matmul(HMat, mod_symbol)
        
        return mod_symbol, HMat, RxSymbol_noAWGN, xbit
    
    def GenerateReceiver(self, RxSymbol_noAWGN, HMat, SNRdBLow, SNRdBHigh):
        
        RandSNRdB = np.random.uniform(low=SNRdBLow, high=SNRdBHigh, size=(self.TestDataLen, 1, 1))
        SNR = torch.tensor(10**(RandSNRdB/10), dtype=torch.float, device=self.device)
        
        # Noise variance & adding AWGN
        # Nv = torch.norm(RxSymbol_noAWGN)**2/(SNR*2*self.TestDataLen*self.RxAntNum*self.Es)
        # noise = torch.randn(self.TestDataLen, 2*self.RxAntNum, 1, device=self.device) * torch.sqrt(Nv*self.Es)
        Nv = torch.norm(RxSymbol_noAWGN)**2/(SNR*2*self.TestDataLen*self.RxAntNum)
        noise = torch.randn(self.TestDataLen, 2*self.RxAntNum, 1, device=self.device) * torch.sqrt(Nv)
        RxSymbol = RxSymbol_noAWGN + noise
        
        # EPA-SORI
        # 1. 初始化参数
        zeta = math.sqrt(self.TxAntNum/self.RxAntNum)
        lamb_min = 2*self.RxAntNum*(1-zeta)**2 # + Nv[0, 0, 0]
        lamb_max = 2*self.RxAntNum*(1+zeta)**2 # + Nv[0, 0, 0]
        gamma = 2/(lamb_max + lamb_min)
        delta = (lamb_max - lamb_min) / (lamb_max + lamb_min)
        alpha = 2 /(1+math.sqrt(1-delta**2))
        
        # Pre-compute frequently used matrices
        sigma_n2 = Nv*torch.ones_like(self.x_set)
        HTy = torch.matmul(HMat.transpose(-2, -1), RxSymbol)
        HTH = torch.matmul(HMat.transpose(-2, -1), HMat)
        # I_unit = torch.eye(2*self.TxAntNum, device=self.device).unsqueeze(0)
        W = HTH + torch.diag_embed(sigma_n2.squeeze(-1))
        D = torch.diagonal(W, dim1=-1, dim2=-2).unsqueeze(-1)
        
        # 3. SORI 外部迭代
        mu_prev = torch.zeros_like(self.x_set, device=self.device)
        mu_curr = gamma * HTy
        # print(alpha,  gamma)
        # print(omega )
        for niter in range(self.Tmax):
            r = HTy - W @ mu_curr
            mu_next = mu_prev + alpha * gamma * r + alpha * (mu_curr - mu_prev)
            mu_prev = mu_curr
            mu_curr = mu_next

            _, indices = torch.min((mu_curr - self.Cons)**2, dim=-1, keepdim=True)
            # RxBits = bitCons[indices]
            # error_sub[nEN, ] =  torch.sum(RxBits != ub).float()           
        sigma2 = 1.0 / D
        t2 = mu_curr.clone()
        
        # 4. 内部 EPA 更新
        for iter in range(self.MaxIter):
            # Step 1: 最近点匹配
            _, indices = torch.min((t2 - self.Cons) ** 2, dim=-1, keepdim=True)
            eta_hat = self.Cons[indices]

            # Step 2: 干扰抵消
            m_i = HTy - HTH.matmul(eta_hat) 
            # Step 3: 更新
            t = m_i * sigma2 + eta_hat
            t2 = (1 - self.beta) * t2 + self.beta * t

        xbit_EPA = self.bitCons[indices]
        comp = torch.where(xbit_EPA == self.xbit)
        CorF = len(comp[0])

        error = 1-CorF/(2*self.TxAntNum*self.TestDataLen*self.bitperSym)
        # print("标准误差为：",error)

        # # MMSE-WeJi
        # W = HTH + Nv*I_unit
        # D = torch.diag_embed(torch.diagonal(W, dim1=-2, dim2=-1))
        # E = W - D  
        # Dinv = torch.inverse(D)  
        # R = torch.matmul(Dinv, E)
        
        # T = torch.matmul(Dinv, HTy)
        # x_hat = torch.matmul(I_unit-R, T)
    
        # Bw = (1-self.weight)*I_unit - self.weight*R
        
        # F = self.weight*T
        
        # for _ in range(self.MaxIter):
        #     x_hat = torch.matmul(Bw, x_hat) + F
            
        # _, indices = torch.min((x_hat - self.Cons) ** 2, dim=-1, keepdim=True)
        # xbit_MMSE = self.bitCons[indices]
        
        return RxSymbol, Nv, error,CorF

    
    def TestSimilarity(self, SNRdBLow, SNRdBHigh,  IPB, FPB):
        y, Nv, H, xbit = self.y_set, self.Nv_set, self.HMat, self.xbit
        x = self.x_set
       
        Iter = FPB[-1]
        # MMSE detection
        # I_unit = torch.eye(2*self.TxAntNum, device=self.device).unsqueeze(0)
        H_Q = self.fix_array(H, IPB[self.QSname.index('H')], FPB[self.QSname.index('H')])
        y_Q = self.fix_array(y, IPB[self.QSname.index('y')], FPB[self.QSname.index('y')])
        Nv_Q = self.fix_array(Nv, IPB[self.QSname.index('Nv')], FPB[self.QSname.index('Nv')])
        
        # 1. 初始化参数
        zeta = math.sqrt(self.TxAntNum/self.RxAntNum)
        lamb_min = 2*self.RxAntNum*(1-zeta)**2 # + Nv[0, 0, 0]
        lamb_max = 2*self.RxAntNum*(1+zeta)**2 # + Nv[0, 0, 0]
        gamma = 2/(lamb_max + lamb_min)
        delta = (lamb_max - lamb_min) / (lamb_max + lamb_min)
        alpha = 2 /(1+math.sqrt(1-delta**2))
        sigma_n2 = Nv_Q*torch.ones_like(x)
        
        HTy = torch.matmul(H_Q.transpose(-2, -1), y_Q)
        HTH = torch.matmul(H_Q.transpose(-2, -1), H_Q)
        HTy_Q = self.fix_array(HTy, IPB[self.QSname.index('HTy')], FPB[self.QSname.index('HTy')])
        HTH_Q = self.fix_array(HTH, IPB[self.QSname.index('HTH')], FPB[self.QSname.index('HTH')])

        W = HTH_Q + torch.diag_embed(sigma_n2.squeeze(-1))
        # W_Q = self.fix_array(W, IPB[self.QSname.index('W')], FPB[self.QSname.index('W')])
        D = torch.diagonal(W, dim1=-1, dim2=-2).unsqueeze(-1)

        # 3. SORI 外部迭代
        mu_prev = torch.zeros_like(x, device=self.device)
        # mu_prev_Q = fix_array(mu_prev, best_QS[QSname.index('mu_prev')]).requires_grad_(True)
        mu_curr = gamma * HTy_Q
        mu_curr_Q = self.fix_array(mu_curr, IPB[self.QSname.index('mu_curr')], FPB[self.QSname.index('mu_curr')])
        for niter in range(self.Tmax):
            W_sub = W @ mu_curr_Q
            W_sub_Q = self.fix_array(W_sub, IPB[self.QSname.index('W_sub')], FPB[self.QSname.index('W_sub')])
            r = HTy_Q - W_sub_Q
            # r_Q = self.fix_array(r, IPB[self.QSname.index('r')], FPB[self.QSname.index('r')])
            
            mu_next = mu_prev + alpha * gamma * r + alpha * (mu_curr_Q - mu_prev)
            mu_next_Q = self.fix_array(mu_next, IPB[self.QSname.index('mu_next')], FPB[self.QSname.index('mu_next')])
            mu_prev = mu_curr_Q
            mu_curr_Q = mu_next_Q

            _, indices = torch.min((mu_curr - self.Cons)**2, dim=-1, keepdim=True)

        sigma2 = 1.0 / D
        sigma2_Q = self.fix_array(sigma2, IPB[self.QSname.index('sigma2')], FPB[self.QSname.index('sigma2')])
        t2 = mu_curr_Q.clone()
        t2_Q = self.fix_array(t2, IPB[self.QSname.index('t2')], FPB[self.QSname.index('t2')])

        for iter in range(self.MaxIter):
            # Step 1: 最近点匹配
            _, indicesQ = torch.min((t2_Q - self.Cons) ** 2, dim=-1, keepdim=True)
            eta_hat = self.Cons[indicesQ]
            eta_hat_Q = self.fix_array(eta_hat, IPB[self.QSname.index('eta_hat')], FPB[self.QSname.index('eta_hat')])
            # print("eta_hat requires_grad:", eta_hat.requires_grad)
            
            # Step 2: 干扰抵消
            inter = HTH_Q.matmul(eta_hat_Q)
            inter_Q = self.fix_array(inter, IPB[self.QSname.index('inter')], FPB[self.QSname.index('inter')])
            m_i = HTy_Q - inter_Q
            # m_i_Q = self.fix_array(m_i, IPB[self.QSname.index('m_i')], FPB[self.QSname.index('m_i')])
            # print("m_i requires_grad:", m_i.requires_grad)
            # Step 3: 更新
            t = m_i * sigma2_Q + eta_hat_Q
            t_Q = self.fix_array(t, IPB[self.QSname.index('t')], FPB[self.QSname.index('t')])
            t2 = (1 - self.beta) * t2_Q + self.beta * t_Q
            t2_Q = self.fix_array(t2, IPB[self.QSname.index('t2')], FPB[self.QSname.index('t2')])
            
        RxbitQ = self.bitCons[indicesQ]
        comp_Q = torch.where(RxbitQ == xbit)
        CorQ = len(comp_Q[0])
       
        return CorQ, self.CorF

    def GetQuanSample(self):
        samples = []
       
        samples.append((self.y_set, 'y'))
        samples.append((self.HMat, 'H'))
        samples.append((self.Nv_set, 'Nv'))
        
        zeta = math.sqrt(self.TxAntNum/self.RxAntNum)
        lamb_min = 2*self.RxAntNum*(1-zeta)**2 # + Nv[0, 0, 0]
        lamb_max = 2*self.RxAntNum*(1+zeta)**2 # + Nv[0, 0, 0]
        gamma = 2/(lamb_max + lamb_min)
        delta = (lamb_max - lamb_min) / (lamb_max + lamb_min)
        alpha = 2 /(1+math.sqrt(1-delta**2))

        sigma_n2 = self.Nv_set*torch.ones_like(self.x_set)
        HTy = torch.matmul(self.HMat.transpose(-2, -1), self.y_set)
        HTH = torch.matmul(self.HMat.transpose(-2, -1), self.HMat)
        samples.append((HTy, 'HTy'))
        samples.append((HTH, 'HTH'))

        W = HTH + torch.diag_embed(sigma_n2.squeeze(-1))
        # samples.append((W, 'W')) 
        D = torch.diagonal(W, dim1=-1, dim2=-2).unsqueeze(-1)

        # 3. SORI 外部迭代
        mu_prev = torch.zeros_like(self.x_set, device=self.device)
        mu_curr = gamma * HTy
        samples.append((mu_curr, 'mu_curr'))
        # print(alpha,  gamma)
        # print(omega )
        for niter in range(self.Tmax):
            W_sub = W @ mu_curr
            samples.append((W_sub, 'W_sub'))
            r = HTy - W_sub
            # samples.append((r, 'r'))
            
            mu_next = mu_prev + alpha * gamma * r + alpha * (mu_curr - mu_prev)
            samples.append((mu_next, 'mu_next'))
            
            mu_prev = mu_curr
            mu_curr = mu_next

        sigma2 = 1.0 / D
        samples.append((sigma2, 'sigma2'))
        t2 = mu_curr.clone()
        samples.append((t2, 't2'))

        # 4. 内部 EPA 更新
        for iter in range(self.MaxIter):
            # Step 1: 最近点匹配
            _, indices = torch.min((t2 - self.Cons) ** 2, dim=-1, keepdim=True)
            eta_hat = self.Cons[indices]
            samples.append((eta_hat, 'eta_hat'))
            
            # Step 2: 干扰抵消
            inter = HTH.matmul(eta_hat)
            samples.append((inter, 'inter'))
            m_i = HTy - inter
            # samples.append((m_i, 'm_i'))
            
            # Step 3: 更新
            t = m_i * sigma2 + eta_hat
            samples.append((t, 't'))
            t2 = (1 - self.beta) * t2 + self.beta * t
            samples.append((t2, 't2'))

        return samples
