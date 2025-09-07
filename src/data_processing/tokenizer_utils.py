"""
分词器工具

作者：五更琉璃
日期：2025年9月7日

提供分词、编码和文本处理功能
"""

import torch
from transformers import AutoTokenizer
from typing import List, Dict, Any, Optional, Union
import json
from pathlib import Path


class TokenizerUtils:
    """分词器工具类"""
    
    def __init__(self, tokenizer: AutoTokenizer):
        """
        初始化分词器工具
        
        Args:
            tokenizer: Hugging Face分词器
        """
        self.tokenizer = tokenizer
        
        # 设置特殊token
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
    
    def tokenize_text(self, text: str, 
                     max_length: int = 512,
                     padding: str = "max_length",
                     truncation: bool = True,
                     return_tensors: str = "pt") -> Dict[str, torch.Tensor]:
        """
        对文本进行分词和编码
        
        Args:
            text: 输入文本
            max_length: 最大长度
            padding: 填充方式
            truncation: 是否截断
            return_tensors: 返回张量格式
            
        Returns:
            编码后的字典
        """
        return self.tokenizer(
            text,
            max_length=max_length,
            padding=padding,
            truncation=truncation,
            return_tensors=return_tensors
        )
    
    def tokenize_batch(self, texts: List[str], 
                      max_length: int = 512,
                      padding: str = "max_length",
                      truncation: bool = True,
                      return_tensors: str = "pt") -> Dict[str, torch.Tensor]:
        """
        批量分词
        
        Args:
            texts: 文本列表
            max_length: 最大长度
            padding: 填充方式
            truncation: 是否截断
            return_tensors: 返回张量格式
            
        Returns:
            编码后的字典
        """
        return self.tokenizer(
            texts,
            max_length=max_length,
            padding=padding,
            truncation=truncation,
            return_tensors=return_tensors
        )
    
    def decode_tokens(self, token_ids: Union[List[int], torch.Tensor], 
                     skip_special_tokens: bool = True) -> str:
        """
        解码token ID为文本
        
        Args:
            token_ids: token ID列表或张量
            skip_special_tokens: 是否跳过特殊token
            
        Returns:
            解码后的文本
        """
        if isinstance(token_ids, torch.Tensor):
            token_ids = token_ids.tolist()
        
        return self.tokenizer.decode(token_ids, skip_special_tokens=skip_special_tokens)
    
    def get_vocab_size(self) -> int:
        """获取词汇表大小"""
        return self.tokenizer.vocab_size
    
    def get_special_tokens(self) -> Dict[str, int]:
        """获取特殊token"""
        return {
            "pad_token": self.tokenizer.pad_token,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token": self.tokenizer.eos_token,
            "eos_token_id": self.tokenizer.eos_token_id,
            "bos_token": self.tokenizer.bos_token,
            "bos_token_id": self.tokenizer.bos_token_id,
            "unk_token": self.tokenizer.unk_token,
            "unk_token_id": self.tokenizer.unk_token_id,
        }
    
    def create_attention_mask(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        创建注意力掩码
        
        Args:
            input_ids: 输入ID张量
            
        Returns:
            注意力掩码张量
        """
        return (input_ids != self.tokenizer.pad_token_id).long()
    
    def truncate_sequences(self, sequences: List[str], 
                          max_length: int = 512) -> List[str]:
        """
        截断序列到指定长度
        
        Args:
            sequences: 文本序列列表
            max_length: 最大长度
            
        Returns:
            截断后的序列
        """
        truncated = []
        for seq in sequences:
            # 分词
            tokens = self.tokenizer.encode(seq, add_special_tokens=False)
            
            # 截断
            if len(tokens) > max_length - 2:  # 预留特殊token空间
                tokens = tokens[:max_length - 2]
            
            # 解码
            truncated_seq = self.tokenizer.decode(tokens, skip_special_tokens=True)
            truncated.append(truncated_seq)
        
        return truncated
    
    def create_prompt_template(self, template: str, 
                              input_variables: List[str]) -> str:
        """
        创建提示模板
        
        Args:
            template: 模板字符串
            input_variables: 输入变量列表
            
        Returns:
            格式化后的模板
        """
        # 简单的模板格式化
        formatted_template = template
        for i, var in enumerate(input_variables):
            placeholder = f"{{{var}}}"
            formatted_template = formatted_template.replace(placeholder, f"{{input_{i}}}")
        
        return formatted_template
    
    def prepare_for_training(self, texts: List[str], 
                           labels: Optional[List[Any]] = None,
                           max_length: int = 512) -> Dict[str, torch.Tensor]:
        """
        为训练准备数据
        
        Args:
            texts: 文本列表
            labels: 标签列表（可选）
            max_length: 最大长度
            
        Returns:
            训练数据字典
        """
        # 分词
        encoded = self.tokenize_batch(
            texts,
            max_length=max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        
        # 创建注意力掩码
        attention_mask = self.create_attention_mask(encoded["input_ids"])
        
        result = {
            "input_ids": encoded["input_ids"],
            "attention_mask": attention_mask
        }
        
        # 添加标签（如果有）
        if labels is not None:
            if isinstance(labels[0], (int, float)):
                result["labels"] = torch.tensor(labels, dtype=torch.long)
            else:
                # 处理文本标签
                label_encoded = self.tokenize_batch(
                    [str(label) for label in labels],
                    max_length=max_length,
                    padding="max_length",
                    truncation=True,
                    return_tensors="pt"
                )
                result["labels"] = label_encoded["input_ids"]
        
        return result
    
    def analyze_token_distribution(self, texts: List[str]) -> Dict[str, Any]:
        """
        分析token分布
        
        Args:
            texts: 文本列表
            
        Returns:
            分布统计信息
        """
        all_tokens = []
        token_lengths = []
        
        for text in texts:
            tokens = self.tokenizer.encode(text, add_special_tokens=False)
            all_tokens.extend(tokens)
            token_lengths.append(len(tokens))
        
        # 统计信息
        stats = {
            "total_tokens": len(all_tokens),
            "unique_tokens": len(set(all_tokens)),
            "avg_length": sum(token_lengths) / len(token_lengths) if token_lengths else 0,
            "min_length": min(token_lengths) if token_lengths else 0,
            "max_length": max(token_lengths) if token_lengths else 0,
            "vocab_usage": len(set(all_tokens)) / self.tokenizer.vocab_size * 100
        }
        
        return stats
    
    def save_tokenizer(self, save_path: str) -> bool:
        """
        保存分词器
        
        Args:
            save_path: 保存路径
            
        Returns:
            是否保存成功
        """
        try:
            self.tokenizer.save_pretrained(save_path)
            print(f"分词器已保存到: {save_path}")
            return True
        except Exception as e:
            print(f"保存分词器失败: {e}")
            return False
    
    def load_tokenizer(self, load_path: str) -> bool:
        """
        加载分词器
        
        Args:
            load_path: 加载路径
            
        Returns:
            是否加载成功
        """
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(load_path)
            print(f"分词器已从 {load_path} 加载")
            return True
        except Exception as e:
            print(f"加载分词器失败: {e}")
            return False
