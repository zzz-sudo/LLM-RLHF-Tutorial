"""
奖励模型

作者：五更琉璃
日期：2025年9月7日

实现基于人类反馈的奖励模型
"""

import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import json


class RewardDataset(Dataset):
    """奖励模型数据集"""
    
    def __init__(self, data: List[Dict[str, Any]], tokenizer, max_length: int = 512):
        """
        初始化数据集
        
        Args:
            data: 数据列表
            tokenizer: 分词器
            max_length: 最大长度
        """
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        
        # 获取文本和奖励分数
        text = item.get("text", "")
        reward = item.get("reward", 0.0)
        
        # 分词
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "reward": torch.tensor(reward, dtype=torch.float32)
        }


class RewardModel(nn.Module):
    """奖励模型"""
    
    def __init__(self, 
                 base_model_name: str,
                 hidden_size: int = 768,
                 dropout: float = 0.1):
        """
        初始化奖励模型
        
        Args:
            base_model_name: 基础模型名称
            hidden_size: 隐藏层大小
            dropout: Dropout率
        """
        super().__init__()
        
        # 加载基础模型
        self.base_model = AutoModel.from_pretrained(base_model_name)
        self.hidden_size = hidden_size
        
        # 奖励头
        self.reward_head = nn.Sequential(
            nn.Linear(self.base_model.config.hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, 1)
        )
        
        # 初始化权重
        self._init_weights()
    
    def _init_weights(self):
        """初始化权重"""
        for module in self.reward_head:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
    
    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            input_ids: 输入ID
            attention_mask: 注意力掩码
            
        Returns:
            奖励分数
        """
        # 获取基础模型输出
        outputs = self.base_model(input_ids=input_ids, attention_mask=attention_mask)
        
        # 使用[CLS]标记或平均池化
        if hasattr(self.base_model.config, 'pooler_output') and self.base_model.config.pooler_output:
            pooled_output = outputs.pooler_output
        else:
            # 使用平均池化
            pooled_output = outputs.last_hidden_state.mean(dim=1)
        
        # 计算奖励分数
        reward = self.reward_head(pooled_output)
        
        return reward.squeeze(-1)
    
    def predict_reward(self, text: str, tokenizer) -> float:
        """
        预测单个文本的奖励分数
        
        Args:
            text: 输入文本
            tokenizer: 分词器
            
        Returns:
            奖励分数
        """
        self.eval()
        
        with torch.no_grad():
            encoding = tokenizer(
                text,
                max_length=512,
                padding="max_length",
                truncation=True,
                return_tensors="pt"
            )
            
            input_ids = encoding["input_ids"].to(self.device)
            attention_mask = encoding["attention_mask"].to(self.device)
            
            reward = self.forward(input_ids, attention_mask)
            
            return reward.item()
    
    def train_reward_model(self, 
                          train_data: List[Dict[str, Any]],
                          val_data: Optional[List[Dict[str, Any]]] = None,
                          num_epochs: int = 3,
                          batch_size: int = 8,
                          learning_rate: float = 1e-5,
                          device: str = "cuda"):
        """
        训练奖励模型
        
        Args:
            train_data: 训练数据
            val_data: 验证数据
            num_epochs: 训练轮数
            batch_size: 批次大小
            learning_rate: 学习率
            device: 设备
        """
        self.to(device)
        
        # 创建数据集
        train_dataset = RewardDataset(train_data, self.base_model.config.name_or_path)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        
        val_loader = None
        if val_data:
            val_dataset = RewardDataset(val_data, self.base_model.config.name_or_path)
            val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        
        # 优化器和损失函数
        optimizer = torch.optim.AdamW(self.parameters(), lr=learning_rate)
        criterion = nn.MSELoss()
        
        # 训练循环
        for epoch in range(num_epochs):
            self.train()
            total_loss = 0
            
            for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}"):
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                rewards = batch["reward"].to(device)
                
                optimizer.zero_grad()
                
                # 前向传播
                pred_rewards = self.forward(input_ids, attention_mask)
                loss = criterion(pred_rewards, rewards)
                
                # 反向传播
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
            
            avg_loss = total_loss / len(train_loader)
            print(f"Epoch {epoch+1}, 训练损失: {avg_loss:.4f}")
            
            # 验证
            if val_loader:
                self.eval()
                val_loss = 0
                
                with torch.no_grad():
                    for batch in val_loader:
                        input_ids = batch["input_ids"].to(device)
                        attention_mask = batch["attention_mask"].to(device)
                        rewards = batch["reward"].to(device)
                        
                        pred_rewards = self.forward(input_ids, attention_mask)
                        loss = criterion(pred_rewards, rewards)
                        val_loss += loss.item()
                
                avg_val_loss = val_loss / len(val_loader)
                print(f"Epoch {epoch+1}, 验证损失: {avg_val_loss:.4f}")
    
    def save_model(self, save_path: str):
        """
        保存模型
        
        Args:
            save_path: 保存路径
        """
        torch.save({
            'model_state_dict': self.state_dict(),
            'config': {
                'hidden_size': self.hidden_size,
                'base_model_name': self.base_model.config.name_or_path
            }
        }, save_path)
        print(f"奖励模型已保存到: {save_path}")
    
    @classmethod
    def load_model(cls, load_path: str, device: str = "cuda"):
        """
        加载模型
        
        Args:
            load_path: 加载路径
            device: 设备
            
        Returns:
            加载的模型
        """
        checkpoint = torch.load(load_path, map_location=device)
        config = checkpoint['config']
        
        model = cls(
            base_model_name=config['base_model_name'],
            hidden_size=config['hidden_size']
        )
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(device)
        
        print(f"奖励模型已从 {load_path} 加载")
        return model


class HumanFeedbackCollector:
    """人类反馈收集器"""
    
    def __init__(self, feedback_file: str = "human_feedback.json"):
        """
        初始化反馈收集器
        
        Args:
            feedback_file: 反馈文件路径
        """
        self.feedback_file = feedback_file
        self.feedback_data = []
    
    def collect_feedback(self, 
                        prompt: str, 
                        responses: List[str],
                        scores: List[float]) -> None:
        """
        收集人类反馈
        
        Args:
            prompt: 输入提示
            responses: 模型回复列表
            scores: 人类评分列表
        """
        feedback_item = {
            "prompt": prompt,
            "responses": responses,
            "scores": scores,
            "timestamp": str(np.datetime64('now'))
        }
        
        self.feedback_data.append(feedback_item)
        self.save_feedback()
    
    def save_feedback(self):
        """保存反馈数据"""
        with open(self.feedback_file, 'w', encoding='utf-8') as f:
            json.dump(self.feedback_data, f, ensure_ascii=False, indent=2)
    
    def load_feedback(self) -> List[Dict[str, Any]]:
        """加载反馈数据"""
        try:
            with open(self.feedback_file, 'r', encoding='utf-8') as f:
                self.feedback_data = json.load(f)
            return self.feedback_data
        except FileNotFoundError:
            return []
    
    def create_training_data(self) -> List[Dict[str, Any]]:
        """
        创建训练数据
        
        Returns:
            训练数据列表
        """
        training_data = []
        
        for item in self.feedback_data:
            prompt = item["prompt"]
            responses = item["responses"]
            scores = item["scores"]
            
            for response, score in zip(responses, scores):
                training_data.append({
                    "text": f"提示: {prompt}\\n回复: {response}",
                    "reward": score
                })
        
        return training_data
    
    def get_statistics(self) -> Dict[str, Any]:
        """获取反馈统计信息"""
        if not self.feedback_data:
            return {"total_feedback": 0}
        
        all_scores = []
        for item in self.feedback_data:
            all_scores.extend(item["scores"])
        
        return {
            "total_feedback": len(self.feedback_data),
            "total_responses": sum(len(item["responses"]) for item in self.feedback_data),
            "avg_score": np.mean(all_scores) if all_scores else 0,
            "std_score": np.std(all_scores) if all_scores else 0,
            "min_score": np.min(all_scores) if all_scores else 0,
            "max_score": np.max(all_scores) if all_scores else 0
        }
