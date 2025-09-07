"""
PPO训练器

作者：五更琉璃
日期：2025年9月7日

实现基于PPO算法的强化学习训练
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
from tqdm import tqdm
import json
from transformers import AutoTokenizer, AutoModelForCausalLM


class PPOTrainer:
    """PPO训练器"""
    
    def __init__(self, 
                 model: AutoModelForCausalLM,
                 tokenizer: AutoTokenizer,
                 reward_model: nn.Module,
                 config: Dict[str, Any]):
        """
        初始化PPO训练器
        
        Args:
            model: 要训练的模型
            tokenizer: 分词器
            reward_model: 奖励模型
            config: 训练配置
        """
        self.model = model
        self.tokenizer = tokenizer
        self.reward_model = reward_model
        self.config = config
        
        # 创建参考模型（用于计算KL散度）
        self.ref_model = AutoModelForCausalLM.from_pretrained(
            model.config.name_or_path
        )
        self.ref_model.eval()
        
        # 设置设备
        self.device = next(model.parameters()).device
        self.model.to(self.device)
        self.reward_model.to(self.device)
        self.ref_model.to(self.device)
        
        # 训练参数
        self.ppo_epochs = config.get("ppo_epochs", 4)
        self.cliprange = config.get("cliprange", 0.2)
        self.vf_coef = config.get("vf_coef", 0.1)
        self.ent_coef = config.get("ent_coef", 0.01)
        self.learning_rate = config.get("learning_rate", 1e-6)
        self.batch_size = config.get("batch_size", 4)
        
        # 优化器
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), 
            lr=self.learning_rate
        )
    
    def generate_responses(self, 
                          prompts: List[str], 
                          max_length: int = 256,
                          num_responses: int = 4) -> List[Dict[str, Any]]:
        """
        生成回复
        
        Args:
            prompts: 输入提示列表
            max_length: 最大生成长度
            num_responses: 每个提示生成的回复数量
            
        Returns:
            生成结果列表
        """
        self.model.eval()
        results = []
        
        with torch.no_grad():
            for prompt in prompts:
                prompt_encoding = self.tokenizer(
                    prompt, 
                    return_tensors="pt"
                ).to(self.device)
                
                # 生成多个回复
                generated = self.model.generate(
                    prompt_encoding["input_ids"],
                    attention_mask=prompt_encoding["attention_mask"],
                    max_length=max_length,
                    num_return_sequences=num_responses,
                    do_sample=True,
                    temperature=0.7,
                    pad_token_id=self.tokenizer.eos_token_id
                )
                
                # 解码回复
                responses = []
                for gen in generated:
                    response = self.tokenizer.decode(
                        gen[prompt_encoding["input_ids"].shape[1]:],
                        skip_special_tokens=True
                    )
                    responses.append(response)
                
                results.append({
                    "prompt": prompt,
                    "responses": responses
                })
        
        return results
    
    def compute_rewards(self, 
                       prompts: List[str], 
                       responses: List[List[str]]) -> List[List[float]]:
        """
        计算奖励分数
        
        Args:
            prompts: 输入提示列表
            responses: 回复列表
            
        Returns:
            奖励分数列表
        """
        self.reward_model.eval()
        all_rewards = []
        
        with torch.no_grad():
            for prompt, response_list in zip(prompts, responses):
                prompt_rewards = []
                
                for response in response_list:
                    # 构建完整文本
                    full_text = f"提示: {prompt}\\n回复: {response}"
                    
                    # 计算奖励分数
                    reward = self.reward_model.predict_reward(full_text, self.tokenizer)
                    prompt_rewards.append(reward)
                
                all_rewards.append(prompt_rewards)
        
        return all_rewards
    
    def compute_kl_divergence(self, 
                             input_ids: torch.Tensor,
                             attention_mask: torch.Tensor,
                             logits: torch.Tensor) -> torch.Tensor:
        """
        计算KL散度
        
        Args:
            input_ids: 输入ID
            attention_mask: 注意力掩码
            logits: 模型输出logits
            
        Returns:
            KL散度
        """
        with torch.no_grad():
            ref_logits = self.ref_model(input_ids, attention_mask=attention_mask).logits
        
        # 计算KL散度
        kl_div = F.kl_div(
            F.log_softmax(logits, dim=-1),
            F.softmax(ref_logits, dim=-1),
            reduction="batchmean"
        )
        
        return kl_div
    
    def compute_entropy(self, logits: torch.Tensor) -> torch.Tensor:
        """
        计算熵
        
        Args:
            logits: 模型输出logits
            
        Returns:
            熵值
        """
        probs = F.softmax(logits, dim=-1)
        log_probs = F.log_softmax(logits, dim=-1)
        entropy = -(probs * log_probs).sum(dim=-1).mean()
        
        return entropy
    
    def ppo_update(self, 
                   prompts: List[str],
                   responses: List[List[str]],
                   rewards: List[List[float]]) -> Dict[str, float]:
        """
        PPO更新步骤
        
        Args:
            prompts: 输入提示
            responses: 回复列表
            rewards: 奖励分数
            
        Returns:
            训练统计信息
        """
        self.model.train()
        
        total_loss = 0
        total_policy_loss = 0
        total_value_loss = 0
        total_kl_div = 0
        total_entropy = 0
        
        # 准备训练数据
        all_inputs = []
        all_rewards = []
        
        for prompt, response_list, reward_list in zip(prompts, responses, rewards):
            for response, reward in zip(response_list, reward_list):
                full_text = f"提示: {prompt}\\n回复: {response}"
                encoding = self.tokenizer(
                    full_text,
                    max_length=512,
                    padding="max_length",
                    truncation=True,
                    return_tensors="pt"
                )
                
                all_inputs.append({
                    "input_ids": encoding["input_ids"].squeeze(0),
                    "attention_mask": encoding["attention_mask"].squeeze(0)
                })
                all_rewards.append(reward)
        
        # 分批训练
        for i in range(0, len(all_inputs), self.batch_size):
            batch_inputs = all_inputs[i:i + self.batch_size]
            batch_rewards = all_rewards[i:i + self.batch_size]
            
            # 准备批次数据
            input_ids = torch.stack([inp["input_ids"] for inp in batch_inputs]).to(self.device)
            attention_mask = torch.stack([inp["attention_mask"] for inp in batch_inputs]).to(self.device)
            rewards = torch.tensor(batch_rewards, dtype=torch.float32).to(self.device)
            
            # 前向传播
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            
            # 计算概率
            probs = F.softmax(logits, dim=-1)
            log_probs = F.log_softmax(logits, dim=-1)
            
            # 计算KL散度
            kl_div = self.compute_kl_divergence(input_ids, attention_mask, logits)
            
            # 计算熵
            entropy = self.compute_entropy(logits)
            
            # 计算策略损失（简化版本）
            policy_loss = -rewards.mean()
            
            # 计算价值损失（如果有价值网络）
            value_loss = torch.tensor(0.0, device=self.device)
            
            # 总损失
            loss = policy_loss + self.vf_coef * value_loss - self.ent_coef * entropy
            
            # 反向传播
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            
            # 累计统计
            total_loss += loss.item()
            total_policy_loss += policy_loss.item()
            total_value_loss += value_loss.item()
            total_kl_div += kl_div.item()
            total_entropy += entropy.item()
        
        # 返回统计信息
        num_batches = len(all_inputs) // self.batch_size + (1 if len(all_inputs) % self.batch_size else 0)
        
        return {
            "loss": total_loss / num_batches,
            "policy_loss": total_policy_loss / num_batches,
            "value_loss": total_value_loss / num_batches,
            "kl_divergence": total_kl_div / num_batches,
            "entropy": total_entropy / num_batches
        }
    
    def train(self, 
              train_prompts: List[str],
              num_iterations: int = 100,
              save_steps: int = 20) -> List[Dict[str, Any]]:
        """
        训练模型
        
        Args:
            train_prompts: 训练提示列表
            num_iterations: 训练迭代次数
            save_steps: 保存步数
            
        Returns:
            训练历史
        """
        training_history = []
        
        for iteration in tqdm(range(num_iterations), desc="PPO训练"):
            # 生成回复
            results = self.generate_responses(train_prompts)
            
            # 提取回复和奖励
            all_prompts = []
            all_responses = []
            all_rewards = []
            
            for result in results:
                prompt = result["prompt"]
                responses = result["responses"]
                
                # 计算奖励
                rewards = self.compute_rewards([prompt], [responses])[0]
                
                all_prompts.append(prompt)
                all_responses.append(responses)
                all_rewards.append(rewards)
            
            # PPO更新
            stats = self.ppo_update(all_prompts, all_responses, all_rewards)
            
            # 记录训练历史
            training_history.append({
                "iteration": iteration + 1,
                **stats
            })
            
            # 打印进度
            if (iteration + 1) % 10 == 0:
                print(f"迭代 {iteration + 1}: 损失={stats['loss']:.4f}, "
                      f"策略损失={stats['policy_loss']:.4f}, "
                      f"KL散度={stats['kl_divergence']:.4f}")
            
            # 保存模型
            if (iteration + 1) % save_steps == 0:
                self.save_model(f"ppo_model_iter_{iteration + 1}.pt")
        
        return training_history
    
    def save_model(self, save_path: str):
        """
        保存模型
        
        Args:
            save_path: 保存路径
        """
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'config': self.config
        }, save_path)
        print(f"PPO模型已保存到: {save_path}")
    
    def load_model(self, load_path: str):
        """
        加载模型
        
        Args:
            load_path: 加载路径
        """
        checkpoint = torch.load(load_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        print(f"PPO模型已从 {load_path} 加载")
    
    def evaluate(self, test_prompts: List[str]) -> Dict[str, Any]:
        """
        评估模型
        
        Args:
            test_prompts: 测试提示列表
            
        Returns:
            评估结果
        """
        self.model.eval()
        
        all_rewards = []
        all_responses = []
        
        with torch.no_grad():
            for prompt in test_prompts:
                # 生成回复
                results = self.generate_responses([prompt], num_responses=1)
                response = results[0]["responses"][0]
                
                # 计算奖励
                reward = self.compute_rewards([prompt], [[response]])[0][0]
                
                all_rewards.append(reward)
                all_responses.append(response)
        
        return {
            "avg_reward": np.mean(all_rewards),
            "std_reward": np.std(all_rewards),
            "min_reward": np.min(all_rewards),
            "max_reward": np.max(all_rewards),
            "responses": all_responses
        }
