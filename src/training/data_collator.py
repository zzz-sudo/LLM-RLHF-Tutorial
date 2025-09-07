"""
数据整理器

作者：五更琉璃
日期：2025年9月7日

提供各种数据整理和批处理功能
"""

import torch
from torch.nn.utils.rnn import pad_sequence
from transformers import DataCollatorForLanguageModeling
from typing import List, Dict, Any, Optional, Union
import numpy as np


class CustomDataCollator:
    """自定义数据整理器"""
    
    def __init__(self, 
                 tokenizer,
                 max_length: int = 512,
                 padding: str = "max_length",
                 truncation: bool = True):
        """
        初始化数据整理器
        
        Args:
            tokenizer: 分词器
            max_length: 最大长度
            padding: 填充方式
            truncation: 是否截断
        """
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.padding = padding
        self.truncation = truncation
    
    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        """
        整理批次数据
        
        Args:
            features: 特征列表
            
        Returns:
            整理后的批次数据
        """
        # 提取所有字段
        batch = {}
        for key in features[0].keys():
            batch[key] = [f[key] for f in features]
        
        # 处理input_ids
        if "input_ids" in batch:
            batch["input_ids"] = self._pad_sequences(
                batch["input_ids"], 
                self.tokenizer.pad_token_id
            )
        
        # 处理attention_mask
        if "attention_mask" in batch:
            batch["attention_mask"] = self._pad_sequences(
                batch["attention_mask"], 
                0
            )
        
        # 处理labels
        if "labels" in batch:
            batch["labels"] = self._pad_sequences(
                batch["labels"], 
                -100
            )
        
        return batch
    
    def _pad_sequences(self, sequences: List[List[int]], pad_value: int) -> torch.Tensor:
        """
        填充序列到相同长度
        
        Args:
            sequences: 序列列表
            pad_value: 填充值
            
        Returns:
            填充后的张量
        """
        # 转换为张量
        sequences = [torch.tensor(seq) for seq in sequences]
        
        # 填充到相同长度
        padded = pad_sequence(sequences, batch_first=True, padding_value=pad_value)
        
        return padded


class InstructionDataCollator:
    """指令数据整理器"""
    
    def __init__(self, 
                 tokenizer,
                 max_length: int = 512,
                 instruction_template: str = "指令: {instruction}\\n输入: {input}\\n输出: {output}"):
        """
        初始化指令数据整理器
        
        Args:
            tokenizer: 分词器
            max_length: 最大长度
            instruction_template: 指令模板
        """
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.instruction_template = instruction_template
    
    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        """
        整理指令数据
        
        Args:
            features: 特征列表
            
        Returns:
            整理后的批次数据
        """
        # 构建完整文本
        texts = []
        for feature in features:
            if "instruction" in feature and "input" in feature and "output" in feature:
                text = self.instruction_template.format(
                    instruction=feature["instruction"],
                    input=feature["input"],
                    output=feature["output"]
                )
            elif "text" in feature:
                text = feature["text"]
            else:
                text = str(feature)
            
            texts.append(text)
        
        # 分词
        encoded = self.tokenizer(
            texts,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        
        # 创建labels（用于语言建模）
        labels = encoded["input_ids"].clone()
        
        return {
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
            "labels": labels
        }


class ConversationDataCollator:
    """对话数据整理器"""
    
    def __init__(self, 
                 tokenizer,
                 max_length: int = 512,
                 system_prompt: str = "你是一个有用的AI助手。"):
        """
        初始化对话数据整理器
        
        Args:
            tokenizer: 分词器
            max_length: 最大长度
            system_prompt: 系统提示
        """
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.system_prompt = system_prompt
    
    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        """
        整理对话数据
        
        Args:
            features: 特征列表
            
        Returns:
            整理后的批次数据
        """
        texts = []
        
        for feature in features:
            if "messages" in feature:
                # 多轮对话格式
                conversation = self.system_prompt + "\\n"
                for message in feature["messages"]:
                    role = message.get("role", "user")
                    content = message.get("content", "")
                    conversation += f"{role}: {content}\\n"
                
                texts.append(conversation)
            elif "conversation" in feature:
                # 单轮对话格式
                texts.append(feature["conversation"])
            else:
                texts.append(str(feature))
        
        # 分词
        encoded = self.tokenizer(
            texts,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        
        # 创建labels
        labels = encoded["input_ids"].clone()
        
        return {
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
            "labels": labels
        }


class ClassificationDataCollator:
    """分类数据整理器"""
    
    def __init__(self, 
                 tokenizer,
                 max_length: int = 512,
                 label_map: Optional[Dict[str, int]] = None):
        """
        初始化分类数据整理器
        
        Args:
            tokenizer: 分词器
            max_length: 最大长度
            label_map: 标签映射
        """
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.label_map = label_map or {}
    
    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        """
        整理分类数据
        
        Args:
            features: 特征列表
            
        Returns:
            整理后的批次数据
        """
        texts = []
        labels = []
        
        for feature in features:
            # 提取文本
            if "text" in feature:
                text = feature["text"]
            elif "sentence1" in feature and "sentence2" in feature:
                text = f"句子1: {feature['sentence1']}\\n句子2: {feature['sentence2']}"
            else:
                text = str(feature)
            
            texts.append(text)
            
            # 提取标签
            if "label" in feature:
                label = feature["label"]
                if isinstance(label, str) and label in self.label_map:
                    label = self.label_map[label]
                labels.append(label)
            else:
                labels.append(0)  # 默认标签
        
        # 分词
        encoded = self.tokenizer(
            texts,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        
        return {
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
            "labels": torch.tensor(labels, dtype=torch.long)
        }


class DataCollatorFactory:
    """数据整理器工厂"""
    
    @staticmethod
    def create_collator(collator_type: str, 
                       tokenizer,
                       **kwargs) -> Any:
        """
        创建数据整理器
        
        Args:
            collator_type: 整理器类型
            tokenizer: 分词器
            **kwargs: 其他参数
            
        Returns:
            数据整理器实例
        """
        collators = {
            "custom": CustomDataCollator,
            "instruction": InstructionDataCollator,
            "conversation": ConversationDataCollator,
            "classification": ClassificationDataCollator,
            "language_modeling": DataCollatorForLanguageModeling
        }
        
        if collator_type not in collators:
            raise ValueError(f"未知的整理器类型: {collator_type}")
        
        collator_class = collators[collator_type]
        
        if collator_type == "language_modeling":
            return collator_class(tokenizer=tokenizer, **kwargs)
        else:
            return collator_class(tokenizer=tokenizer, **kwargs)
