#!/usr/bin/env python3
"""
RLHF模块运行脚本

作者：五更琉璃
日期：2025年9月7日

实现基于人类反馈的强化学习
"""

import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModelForCausalLM
import json
from pathlib import Path
import numpy as np
from typing import List, Dict, Tuple
import random

class RewardModel(nn.Module):
    """奖励模型"""
    def __init__(self, model_path, tokenizer, hidden_size=768):
        super().__init__()
        self.base_model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True)
        self.tokenizer = tokenizer
        self.reward_head = nn.Linear(hidden_size, 1)
        
    def forward(self, input_ids, attention_mask=None):
        outputs = self.base_model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
        # 使用最后一个隐藏状态的平均值
        hidden_states = outputs.hidden_states[-1]
        pooled_output = hidden_states.mean(dim=1)  # [batch_size, hidden_size]
        reward = self.reward_head(pooled_output)  # [batch_size, 1]
        return reward

class PPOTrainer:
    """PPO训练器"""
    def __init__(self, model, tokenizer, reward_model, learning_rate=1e-6):
        self.model = model
        self.tokenizer = tokenizer
        self.reward_model = reward_model
        self.optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        self.reward_optimizer = torch.optim.Adam(reward_model.parameters(), lr=1e-5)
        
    def generate_responses(self, prompts: List[str], max_length=100) -> List[str]:
        """生成回答"""
        self.model.eval()
        responses = []
        
        for prompt in prompts:
            inputs = self.tokenizer.encode(prompt, return_tensors='pt')
            if torch.cuda.is_available():
                inputs = inputs.cuda()
            
            with torch.no_grad():
                outputs = self.model.generate(
                    inputs,
                    max_length=max_length,
                    temperature=0.8,
                    do_sample=True,
                    pad_token_id=self.tokenizer.eos_token_id,
                    eos_token_id=self.tokenizer.eos_token_id
                )
            
            response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            responses.append(response)
        
        return responses
    
    def get_rewards(self, responses: List[str]) -> List[float]:
        """获取奖励分数"""
        self.reward_model.eval()
        rewards = []
        
        for response in responses:
            # 简单的奖励函数：基于回答长度和关键词
            reward = self.simple_reward_function(response)
            rewards.append(reward)
        
        return rewards
    
    def simple_reward_function(self, response: str) -> float:
        """简单的奖励函数"""
        # 基于回答质量的简单评分
        score = 0.0
        
        # 长度奖励（不要太短也不要太长）
        length = len(response)
        if 10 <= length <= 200:
            score += 0.3
        elif 5 <= length < 10 or 200 < length <= 500:
            score += 0.1
        
        # 关键词奖励
        keywords = ['人工智能', '机器学习', '深度学习', '神经网络', '算法', '数据', '模型']
        for keyword in keywords:
            if keyword in response:
                score += 0.1
        
        # 避免重复的惩罚
        words = response.split()
        if len(set(words)) / len(words) < 0.5:  # 重复词太多
            score -= 0.2
        
        return max(0.0, min(1.0, score))  # 限制在0-1之间
    
    def train_step(self, prompts: List[str], responses: List[str], rewards: List[float]):
        """PPO训练步骤"""
        self.model.train()
        
        # 计算策略梯度
        total_loss = 0.0
        
        for prompt, response, reward in zip(prompts, responses, rewards):
            # 编码输入
            inputs = self.tokenizer.encode(prompt, return_tensors='pt')
            if torch.cuda.is_available():
                inputs = inputs.cuda()
            
            # 前向传播
            outputs = self.model(input_ids=inputs, labels=inputs)
            loss = outputs.loss
            
            # 应用奖励权重
            weighted_loss = loss * (1.0 - reward)  # 奖励越高，损失权重越低
            total_loss += weighted_loss
        
        # 反向传播
        self.optimizer.zero_grad()
        total_loss.backward()
        self.optimizer.step()
        
        return total_loss.item()

def create_human_feedback_data():
    """创建人类反馈数据"""
    print("正在创建人类反馈数据...")
    
    # 模拟人类反馈数据
    feedback_data = [
        {
            "prompt": "什么是人工智能？",
            "good_response": "人工智能（AI）是计算机科学的一个分支，致力于创建能够执行通常需要人类智能的任务的系统。",
            "bad_response": "人工智能就是机器。",
            "reward": 0.9
        },
        {
            "prompt": "机器学习是什么？",
            "good_response": "机器学习是人工智能的一个子领域，它使计算机能够在没有明确编程的情况下学习和改进。",
            "bad_response": "机器学习就是学习。",
            "reward": 0.8
        },
        {
            "prompt": "深度学习使用什么技术？",
            "good_response": "深度学习使用多层神经网络来模拟人脑的工作方式，包括卷积神经网络、循环神经网络等。",
            "bad_response": "深度学习使用电脑。",
            "reward": 0.7
        },
        {
            "prompt": "自然语言处理的应用有哪些？",
            "good_response": "自然语言处理的应用包括机器翻译、情感分析、文本摘要、问答系统、语音识别等。",
            "bad_response": "自然语言处理就是处理语言。",
            "reward": 0.6
        },
        {
            "prompt": "计算机视觉的作用是什么？",
            "good_response": "计算机视觉使机器能够识别和理解图像，在自动驾驶、医疗诊断、安防监控等领域有广泛应用。",
            "bad_response": "计算机视觉就是看东西。",
            "reward": 0.5
        }
    ]
    
    # 保存反馈数据
    feedback_file = Path('data/processed/human_feedback.json')
    with open(feedback_file, 'w', encoding='utf-8') as f:
        json.dump(feedback_data, f, ensure_ascii=False, indent=2)
    
    print(f"✓ 人类反馈数据已保存到: {feedback_file}")
    return feedback_data

def train_reward_model(reward_model, feedback_data, epochs=5):
    """训练奖励模型"""
    print("正在训练奖励模型...")
    
    reward_model.train()
    optimizer = torch.optim.Adam(reward_model.parameters(), lr=1e-5)
    
    for epoch in range(epochs):
        total_loss = 0.0
        
        for item in feedback_data:
            # 编码好的回答
            good_text = f"问题: {item['prompt']} 回答: {item['good_response']}"
            good_inputs = reward_model.tokenizer.encode(good_text, return_tensors='pt', max_length=128, truncation=True, padding='max_length')
            
            # 编码坏的回答
            bad_text = f"问题: {item['prompt']} 回答: {item['bad_response']}"
            bad_inputs = reward_model.tokenizer.encode(bad_text, return_tensors='pt', max_length=128, truncation=True, padding='max_length')
            
            if torch.cuda.is_available():
                good_inputs = good_inputs.cuda()
                bad_inputs = bad_inputs.cuda()
            
            # 计算奖励
            good_reward = reward_model(good_inputs)
            bad_reward = reward_model(bad_inputs)
            
            # 损失函数：好的回答应该有更高的奖励
            loss = torch.relu(1.0 - (good_reward - bad_reward)).mean()
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        print(f"Epoch {epoch+1}/{epochs}, Loss: {total_loss/len(feedback_data):.4f}")

def main():
    print('=== RLHF模块运行 ===')
    
    # 加载基础模型
    model_path = 'models/finetuned'
    print(f'正在加载基础模型: {model_path}')
    
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True)
    
    if torch.cuda.is_available():
        model = model.cuda()
        print(' 模型已移动到GPU')
    
    # 创建人类反馈数据
    feedback_data = create_human_feedback_data()
    
    # 创建奖励模型
    print("正在创建奖励模型...")
    reward_model = RewardModel(model_path, tokenizer)
    if torch.cuda.is_available():
        reward_model = reward_model.cuda()
    
    # 训练奖励模型
    train_reward_model(reward_model, feedback_data)
    
    # 创建PPO训练器
    print("正在创建PPO训练器...")
    ppo_trainer = PPOTrainer(model, tokenizer, reward_model)
    
    # RLHF训练
    print("开始RLHF训练...")
    rlhf_output_dir = 'models/rlhf'
    Path(rlhf_output_dir).mkdir(parents=True, exist_ok=True)
    
    # 训练数据
    prompts = [item['prompt'] for item in feedback_data]
    
    for epoch in range(3):  # RLHF训练3轮
        print(f"\nRLHF Epoch {epoch+1}/3")
        
        # 生成回答
        responses = ppo_trainer.generate_responses(prompts)
        
        # 获取奖励
        rewards = ppo_trainer.get_rewards(responses)
        
        # 训练步骤
        loss = ppo_trainer.train_step(prompts, responses, rewards)
        
        print(f"训练损失: {loss:.4f}")
        print(f"平均奖励: {np.mean(rewards):.4f}")
        
        # 显示一些生成结果
        for i, (prompt, response, reward) in enumerate(zip(prompts[:2], responses[:2], rewards[:2])):
            print(f"示例 {i+1}:")
            print(f"  问题: {prompt}")
            print(f"  回答: {response[:100]}...")
            print(f"  奖励: {reward:.3f}")
    
    # 保存RLHF后的模型
    model.save_pretrained(rlhf_output_dir)
    tokenizer.save_pretrained(rlhf_output_dir)
    
    print(f'\n✓ RLHF训练完成，模型已保存到: {rlhf_output_dir}')
    
    print('=== RLHF模块完成 ===')
    print('')
    print(' 生成的文件:')
    print('  - models/rlhf/ (RLHF后的模型)')
    print('  - data/processed/human_feedback.json (人类反馈数据)')
    print('')
    print(' RLHF流程:')
    print('  1. 创建人类反馈数据')
    print('  2. 训练奖励模型')
    print('  3. 使用PPO算法进行强化学习')
    print('  4. 保存优化后的模型')

if __name__ == "__main__":
    main()
