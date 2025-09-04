# sensitivity_sort.py
import torch
import math
import time
import numpy as np

class SenAlg:
    def __init__(self, TestDataLen,TxAntNum, RxAntNum, ModType, MaxIter, TestSNRdB, device, beta):
        self.device = device
        self.TestDataLen = TestDataLen
        self.TxAntNum = TxAntNum
        self.RxAntNum = RxAntNum
        self.ModType = ModType
        self.TestSNRdB = TestSNRdB
        # self.SNRthres = 0.1
        self.SNRthres = 0
        self.Tmax = 20
        self.MaxIter = MaxIter
        self.beta = beta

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
        # y, Nv, H, xbit = self.y_set, self.Nv_set, self.HMat, self.xbit
        # x = self.x_set
        
        self.x_set, self.HMat, RxSymbol_noAWGN, self.xbit = self.GenerateTransmitter()
        # _, _, self.xbit_EPA = self.GenerateReceiver(RxSymbol_noAWGN, self.HMat, self.TestSNRdB, self.TestSNRdB)
        # comp = torch.where(self.xbit_EPA==self.xbit)
        # self.CorF = len(comp[0])
        # self.BER_FL = 1-self.CorF/(2*self.TxAntNum*self.TestDataLen*self.bitperSym)
        
        # Generate test data with 0.5 dB loss
        self.y_set, self.Nv_set, error = self.GenerateReceiver(RxSymbol_noAWGN, self.HMat, self.TestSNRdB, self.TestSNRdB)
        self.BER_FL = error
        
        self.QS = []
        self.QSname = ['H', 'y', 'HTH', 'HTy', 'Nv', 'W_sub','sigma2', 'inter', 'mu_curr', 'mu_next', 't2', 'eta_hat', 't' ]
        self.NumVar = len(self.QSname)
        
        best_IB = [8 for i in range(self.NumVar)]
        best_FB = [16 for i in range(self.NumVar)]
        self.best_QS = []
        for i in range(self.NumVar):
            self.best_QS.append([1, best_IB[i], best_FB[i]])
            
        
        self.sorted_vars = self.sort_sensitivity(self.best_QS)
        
        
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
        # HMat = HMat.requires_grad_(True)  # Channel matrix requires grad
        # mod_symbol = mod_symbol.requires_grad_(True)  # Rx symbol needs grad as well
        
        
        return mod_symbol, HMat, RxSymbol_noAWGN, xbit
    
    def GenerateReceiver(self, RxSymbol_noAWGN, HMat, SNRdBLow, SNRdBHigh):
        
        RandSNRdB = np.random.uniform(low=SNRdBLow, high=SNRdBHigh, size=(self.TestDataLen, 1, 1))
        SNR = torch.tensor(10**(RandSNRdB/10), dtype=torch.float, device=self.device)
        
        # Noise variance & adding AWGN
        Nv = torch.norm(RxSymbol_noAWGN)**2/(SNR*2*self.TestDataLen*self.RxAntNum)
        noise = torch.randn(self.TestDataLen, 2*self.RxAntNum, 1, device=self.device) * torch.sqrt(Nv)
        RxSymbol = RxSymbol_noAWGN + noise
        
        # Nv = Nv.requires_grad_(True) 
        # RxSymbol = RxSymbol.requires_grad_(True)
        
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
        
        return RxSymbol, Nv, error
    

    def ste_round(self,x):
        return torch.round(x).detach() - x.detach() + x
    
    def fix_array(self, x, prec):
        FL = float(prec[2])
        PFL = 2**FL
        MFL = 2**(-FL)
        IL = prec[0]+prec[1]
        MIN = -2**(IL-1)+MFL
        MAX = -MIN
        x_bin = x.clamp(MIN,MAX) / MFL
        q = self.ste_round(x_bin) * MFL
        return q
    
    def trace(self,model_loss, var, num_samples=50):
        z = torch.randn_like(var).detach()  # 随机向量
        loss_grad = torch.autograd.grad(model_loss, var, create_graph=True,allow_unused=True)[0]

        # 如果loss_grad为None，直接返回0
        if loss_grad is None:
            print("该变量一阶梯度值为空")
            return torch.tensor(0)
        else:
            hessian_trace = 0
            for _ in range(num_samples):
                z = torch.randn_like(var).detach()  # 每次生成新的随机扰动向量z
                # 计算损失函数梯度与z的逐元素乘积，并将结果求和变为标量
                loss_grad_z = (loss_grad * z).sum()  # 将逐元素乘积求和得到标量
                
                # 计算二阶梯度（Hessian向量积）
                hvp = torch.autograd.grad(loss_grad_z, var, retain_graph=True, allow_unused=True)[0]
                
                # 逐元素相乘并计算和（Hessian迹的近似）
                hessian_trace += (z * hvp).sum()
        
            return hessian_trace / num_samples
    
    def sort_sensitivity(self, best_QS):
        """
        输入：生成的数据和变量列表
        输出：排序后的变量敏感度结果
        """
        
        sensitivity_dict = {}
        y, Nv, H, xbit = self.y_set, self.Nv_set, self.HMat, self.xbit
        x = self.x_set
        
        # === 初始化量化变量 ===
        H_Q = self.fix_array(H, best_QS[self.QSname.index('H')]).requires_grad_(True)
        y_Q = self.fix_array(y, best_QS[self.QSname.index('y')]).requires_grad_(True)
        Nv_Q = self.fix_array(Nv, best_QS[self.QSname.index('Nv')]).requires_grad_(True)
        
        # 1. 初始化参数
        zeta = math.sqrt(self.TxAntNum/self.RxAntNum)
        lamb_min = 2*self.RxAntNum*(1-zeta)**2 # + Nv[0, 0, 0]
        lamb_max = 2*self.RxAntNum*(1+zeta)**2 # + Nv[0, 0, 0]
        gamma = 2/(lamb_max + lamb_min)
        delta = (lamb_max - lamb_min) / (lamb_max + lamb_min)
        alpha = 2 /(1+math.sqrt(1-delta**2))

        sigma_n2 = Nv_Q*torch.ones_like(x)
        HTH = H_Q.transpose(-1, -2).matmul(H_Q)
        HTy = H_Q.transpose(-1, -2).matmul(y_Q)
        HTy_Q = self.fix_array(HTy, best_QS[self.QSname.index('HTy')]).requires_grad_(True)
        HTH_Q = self.fix_array(HTH, best_QS[self.QSname.index('HTH')]).requires_grad_(True)
        
        W = HTH_Q + torch.diag_embed(sigma_n2.squeeze(-1))
        # W_Q = fix_array(W, best_QS[QSname.index('W')])
        D = torch.diagonal(W, dim1=-1, dim2=-2).unsqueeze(-1)

        # 3. SORI 外部迭代
        mu_prev = torch.zeros_like(x, device=self.device)
        # mu_prev_Q = fix_array(mu_prev, best_QS[QSname.index('mu_prev')]).requires_grad_(True)
        mu_curr = gamma * HTy_Q
        mu_curr_Q = self.fix_array(mu_curr, best_QS[self.QSname.index('mu_curr')]).requires_grad_(True)
        for niter in range(self.Tmax):
            W_sub = W @ mu_curr_Q
            W_sub_Q = self.fix_array(W_sub, best_QS[self.QSname.index('W_sub')]).requires_grad_(True)
            r = HTy_Q - W_sub_Q
            # r_Q = fix_array(r, best_QS[QSname.index('r')])
            
            mu_next = mu_prev + alpha * gamma * r + alpha * (mu_curr_Q - mu_prev)
            mu_next_Q = self.fix_array(mu_next, best_QS[self.QSname.index('mu_next')]).requires_grad_(True)
            mu_prev = mu_curr_Q
            mu_curr_Q = mu_next_Q

            _, indices = torch.min((mu_curr_Q - self.Cons)**2, dim=-1, keepdim=True)
            RxBits = self.bitCons[indices]
        sigma2 = 1.0 / D
        sigma2_Q = self.fix_array(sigma2, best_QS[self.QSname.index('sigma2')]).requires_grad_(True)
       
        t2 = mu_curr_Q.clone()
        t2_Q = self.fix_array(t2, best_QS[self.QSname.index('t2')]).requires_grad_(True)

        # 4. 内部 EPA 更新
        for iter in range(self.MaxIter):
            # Step 1: 最近点匹配
            _, indicesQ = torch.min((t2_Q - self.Cons) ** 2, dim=-1, keepdim=True)
            eta_hat = self.Cons[indicesQ]
            eta_hat_Q = self.fix_array(eta_hat, best_QS[self.QSname.index('eta_hat')]).requires_grad_(True)
            # print("eta_hat requires_grad:", eta_hat.requires_grad)
            
            # Step 2: 干扰抵消
            inter = HTH_Q.matmul(eta_hat_Q)
            inter_Q = self.fix_array(inter, best_QS[self.QSname.index('inter')]).requires_grad_(True)
            m_i = HTy_Q - inter_Q
            # m_i_Q = self.fix_array(m_i, IPB[self.QSname.index('m_i')], FPB[self.QSname.index('m_i')])
            # print("m_i requires_grad:", m_i.requires_grad)
            # Step 3: 更新
            t = m_i * sigma2_Q + eta_hat_Q
            t_Q = self.fix_array(t, best_QS[self.QSname.index('t')]).requires_grad_(True)
            t2 = (1 - self.beta) * t2_Q + self.beta * t_Q
            t2_Q = self.fix_array(t2, best_QS[self.QSname.index('t2')])  .requires_grad_(True)
            
        # === loss ===
        # Rxbit2 = self.bitCons[indicesQ]
        # comp2 = torch.where(Rxbit2 == xbit)
        # error = 1-len(comp2[0])/(2*self.TxAntNum*self.TestDataLen*self.bitperSym)
        # print("量化误差为：", error)
        
        loss = torch.norm(t2_Q - x, p=2) ** 2 / (2 * x.shape[0] * self.TxAntNum)
        loss.backward(retain_graph=True)
    
        # === 逐个变量计算敏感度 ===
        local_vars = locals()
        for var_name in self.QSname:
            var = local_vars[var_name] if var_name in local_vars else None
            var_Q = local_vars.get(f"{var_name}_Q", None)
            if var is None or var_Q is None:
                continue
            error = torch.norm(var - var_Q, p=2) ** 2
            sensitivity = self.trace(loss, var_Q)
            sensitivity_dict[var_name] = sensitivity * error
    
        # 排序
        sorted_vars = sorted(sensitivity_dict.items(), key=lambda x: x[1].item(), reverse=False)
        # print("sorted_vars:",sorted_vars)
        print("已完成排序")
        
        return sorted_vars
    
    def update_best_QS(self,var_name, new_frac_bits,best_QS):
        if var_name not in self.QSname:
            raise ValueError(f"{var_name} 不在 QS_name 里")
        idx = self.QSname.index(var_name)
        best_QS[idx][2] = new_frac_bits
        return best_QS


    def MMSE_Q(self, best_QS):#迭加版本
        y, Nv, H, xbit = self.y_set, self.Nv_set, self.HMat, self.xbit
        x = self.x_set
        
        H_Q = self.fix_array(H, best_QS[self.QSname.index('H')])
        y_Q = self.fix_array(y, best_QS[self.QSname.index('y')])
        Nv_Q = self.fix_array(Nv, best_QS[self.QSname.index('Nv')])
        
        # 1. 初始化参数
        zeta = math.sqrt(self.TxAntNum/self.RxAntNum)
        lamb_min = 2*self.RxAntNum*(1-zeta)**2 # + Nv[0, 0, 0]
        lamb_max = 2*self.RxAntNum*(1+zeta)**2 # + Nv[0, 0, 0]
        gamma = 2/(lamb_max + lamb_min)
        delta = (lamb_max - lamb_min) / (lamb_max + lamb_min)
        alpha = 2 /(1+math.sqrt(1-delta**2))

        sigma_n2 = Nv_Q*torch.ones_like(x)
        HTH = H_Q.transpose(-1, -2).matmul(H_Q)
        HTy = H_Q.transpose(-1, -2).matmul(y_Q)
        HTy_Q = self.fix_array(HTy, best_QS[self.QSname.index('HTy')])
        HTH_Q = self.fix_array(HTH, best_QS[self.QSname.index('HTH')])
        
        W = HTH_Q + torch.diag_embed(sigma_n2.squeeze(-1))
        # W_Q = fix_array(W, best_QS[QSname.index('W')])
        D = torch.diagonal(W, dim1=-1, dim2=-2).unsqueeze(-1)

        # 3. SORI 外部迭代
        mu_prev = torch.zeros_like(x, device=self.device)
        # mu_prev_Q = fix_array(mu_prev, best_QS[QSname.index('mu_prev')]).requires_grad_(True)
        mu_curr = gamma * HTy_Q
        mu_curr_Q = self.fix_array(mu_curr, best_QS[self.QSname.index('mu_curr')])
        # print(alpha,  gamma)
        # print(omega )
        for niter in range(self.Tmax):
            W_sub = W @ mu_curr_Q
            W_sub_Q = self.fix_array(W_sub, best_QS[self.QSname.index('W_sub')])
            r = HTy_Q - W_sub_Q
            # r_Q = fix_array(r, best_QS[QSname.index('r')])
            
            mu_next = mu_prev + alpha * gamma * r + alpha * (mu_curr_Q - mu_prev)
            mu_next_Q = self.fix_array(mu_next, best_QS[self.QSname.index('mu_next')])
            mu_prev = mu_curr_Q
            mu_curr_Q = mu_next_Q

            _, indices = torch.min((mu_curr_Q - self.Cons)**2, dim=-1, keepdim=True)
            RxBits = self.bitCons[indices]
        sigma2 = 1.0 / D
        sigma2_Q = self.fix_array(sigma2, best_QS[self.QSname.index('sigma2')])
        t2 = mu_curr_Q.clone()
        t2_Q = self.fix_array(t2, best_QS[self.QSname.index('t2')])

        # 4. 内部 EPA 更新
        for iter in range(self.MaxIter):
            # Step 1: 最近点匹配
            _, indicesQ = torch.min((t2_Q - self.Cons) ** 2, dim=-1, keepdim=True)
            eta_hat = self.Cons[indicesQ]
            eta_hat_Q = self.fix_array(eta_hat, best_QS[self.QSname.index('eta_hat')])
            # print("eta_hat requires_grad:", eta_hat.requires_grad)
            
            # Step 2: 干扰抵消
            inter = HTH_Q.matmul(eta_hat_Q)
            inter_Q = self.fix_array(inter, best_QS[self.QSname.index('inter')])
            m_i = HTy_Q - inter_Q
            # m_i_Q = self.fix_array(m_i, IPB[self.QSname.index('m_i')], FPB[self.QSname.index('m_i')])
            # print("m_i requires_grad:", m_i.requires_grad)
            # Step 3: 更新
            t = m_i * sigma2_Q + eta_hat_Q
            t_Q = self.fix_array(t, best_QS[self.QSname.index('t')])
            t2 = (1 - self.beta) * t2_Q + self.beta * t_Q
            t2_Q = self.fix_array(t2, best_QS[self.QSname.index('t2')])        
                             
        RxbitQ = self.bitCons[indicesQ]
        comp_Q = torch.where(RxbitQ == xbit)
        CorQ = len(comp_Q[0])

        error = 1-CorQ/(2*self.TxAntNum*self.TestDataLen*self.bitperSym)
        
        return error
    
    
    def allocate(self, q1, q2, q3):#迭加版本
        current_QS = [q.copy() for q in self.best_QS]  # 深拷贝
        q2_vars = []
        
        sorted_var_names = [var for var, sens in self.sorted_vars]
        print("sorted_var_names",sorted_var_names)

        for var in sorted_var_names:
            # print("在比较的变量：",var)
            idx = self.QSname.index(var)  # 找到变量在 QSname 中的位置
            current_QS[idx][2] = q2   # 把小数位改成 q2
            error = self.MMSE_Q(current_QS)
            # print("误差:", error)

            if error > 1.5 * self.BER_FL:
                # 超过限制 -> 撤销这一步
                current_QS[idx][2] = q3
                # print("超出")
                break
            else:
                q2_vars.append(var)
                # print("范围内")

        # Step 2: 
        q1_vars = []
        for var in sorted_var_names:
            idx = self.QSname.index(var)
            if current_QS[idx][2] == q2:  # 只能在 7bit 的基础上继续往下
                current_QS[idx][2] = q1
                error = self.MMSE_Q(current_QS)
                # print("误差:", error)

                if error > 1.5 * self.BER_FL:
                    # 超过限制 -> 撤销这一步
                    current_QS[idx][2] = q2
                    # print("超出")
                    break
                else:
                    q1_vars.append(var)
                    # print("范围内")

        # Step 3: 分类输出
        final_q1 = [self.QSname[i] for i, q in enumerate(current_QS) if q[2] == q1]
        final_q2 = [self.QSname[i] for i, q in enumerate(current_QS) if q[2] == q2]
        final_q3 = [self.QSname[i] for i, q in enumerate(current_QS) if q[2] == q3]
        
        print("自动位宽分配结果：")
        print(q1, "-bit 变量:", final_q1)
        print(q2, "-bit 变量:", final_q2)
        print(q3, "-bit 变量:", final_q3)
        
        # alloc_bits = [q[2] for q in current_QS] + [self.MaxIter]  # 加上最后一位迭代次数
        alloc_bits = [q[2] for q in current_QS]

        return alloc_bits