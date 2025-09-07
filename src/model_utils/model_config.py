"""
模型配置管理

作者：五更琉璃
日期：2025年9月7日

提供模型配置和参数管理功能
"""

import yaml
from pathlib import Path
from typing import Dict, Any, Optional, Union
import torch
from dataclasses import dataclass


@dataclass
class ModelConfig:
    """模型配置类"""
    
    # 模型基本信息
    model_name: str
    model_path: str
    model_type: str = "causal_lm"
    
    # 加载配置
    device_map: str = "auto"
    torch_dtype: str = "float16"
    load_in_8bit: bool = False
    load_in_4bit: bool = False
    trust_remote_code: bool = True
    
    # 推理配置
    max_length: int = 2048
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 50
    repetition_penalty: float = 1.1
    do_sample: bool = True
    
    # 训练配置
    learning_rate: float = 5e-5
    batch_size: int = 4
    gradient_accumulation_steps: int = 4
    num_epochs: int = 3
    warmup_steps: int = 100
    weight_decay: float = 0.01
    
    # 优化器配置
    optimizer: str = "adamw"
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_epsilon: float = 1e-8
    
    # 学习率调度
    lr_scheduler: str = "cosine"
    num_warmup_steps: int = 100
    
    # 梯度裁剪
    max_grad_norm: float = 1.0
    
    # 保存配置
    save_steps: int = 500
    eval_steps: int = 500
    logging_steps: int = 100
    
    # 输出目录
    output_dir: str = "models/finetuned"
    logging_dir: str = "logs"
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "model": {
                "name": self.model_name,
                "path": self.model_path,
                "type": self.model_type
            },
            "loading": {
                "device_map": self.device_map,
                "torch_dtype": self.torch_dtype,
                "load_in_8bit": self.load_in_8bit,
                "load_in_4bit": self.load_in_4bit,
                "trust_remote_code": self.trust_remote_code
            },
            "inference": {
                "max_length": self.max_length,
                "temperature": self.temperature,
                "top_p": self.top_p,
                "top_k": self.top_k,
                "repetition_penalty": self.repetition_penalty,
                "do_sample": self.do_sample
            },
            "training": {
                "learning_rate": self.learning_rate,
                "batch_size": self.batch_size,
                "gradient_accumulation_steps": self.gradient_accumulation_steps,
                "num_epochs": self.num_epochs,
                "warmup_steps": self.warmup_steps,
                "weight_decay": self.weight_decay,
                "optimizer": self.optimizer,
                "adam_beta1": self.adam_beta1,
                "adam_beta2": self.adam_beta2,
                "adam_epsilon": self.adam_epsilon,
                "lr_scheduler": self.lr_scheduler,
                "num_warmup_steps": self.num_warmup_steps,
                "max_grad_norm": self.max_grad_norm,
                "save_steps": self.save_steps,
                "eval_steps": self.eval_steps,
                "logging_steps": self.logging_steps,
                "output_dir": self.output_dir,
                "logging_dir": self.logging_dir
            }
        }
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> "ModelConfig":
        """从字典创建配置"""
        model_info = config_dict.get("model", {})
        loading_info = config_dict.get("loading", {})
        inference_info = config_dict.get("inference", {})
        training_info = config_dict.get("training", {})
        
        return cls(
            model_name=model_info.get("name", ""),
            model_path=model_info.get("path", ""),
            model_type=model_info.get("type", "causal_lm"),
            device_map=loading_info.get("device_map", "auto"),
            torch_dtype=loading_info.get("torch_dtype", "float16"),
            load_in_8bit=loading_info.get("load_in_8bit", False),
            load_in_4bit=loading_info.get("load_in_4bit", False),
            trust_remote_code=loading_info.get("trust_remote_code", True),
            max_length=inference_info.get("max_length", 2048),
            temperature=inference_info.get("temperature", 0.7),
            top_p=inference_info.get("top_p", 0.9),
            top_k=inference_info.get("top_k", 50),
            repetition_penalty=inference_info.get("repetition_penalty", 1.1),
            do_sample=inference_info.get("do_sample", True),
            learning_rate=training_info.get("learning_rate", 5e-5),
            batch_size=training_info.get("batch_size", 4),
            gradient_accumulation_steps=training_info.get("gradient_accumulation_steps", 4),
            num_epochs=training_info.get("num_epochs", 3),
            warmup_steps=training_info.get("warmup_steps", 100),
            weight_decay=training_info.get("weight_decay", 0.01),
            optimizer=training_info.get("optimizer", "adamw"),
            adam_beta1=training_info.get("adam_beta1", 0.9),
            adam_beta2=training_info.get("adam_beta2", 0.999),
            adam_epsilon=training_info.get("adam_epsilon", 1e-8),
            lr_scheduler=training_info.get("lr_scheduler", "cosine"),
            num_warmup_steps=training_info.get("num_warmup_steps", 100),
            max_grad_norm=training_info.get("max_grad_norm", 1.0),
            save_steps=training_info.get("save_steps", 500),
            eval_steps=training_info.get("eval_steps", 500),
            logging_steps=training_info.get("logging_steps", 100),
            output_dir=training_info.get("output_dir", "models/finetuned"),
            logging_dir=training_info.get("logging_dir", "logs")
        )


class ConfigManager:
    """配置管理器"""
    
    def __init__(self, config_dir: str = "config"):
        """
        初始化配置管理器
        
        Args:
            config_dir: 配置文件目录
        """
        self.config_dir = Path(config_dir)
        self.config_dir.mkdir(parents=True, exist_ok=True)
    
    def load_config(self, config_file: str) -> ModelConfig:
        """
        加载配置文件
        
        Args:
            config_file: 配置文件路径
            
        Returns:
            模型配置对象
        """
        config_path = self.config_dir / config_file
        
        if not config_path.exists():
            raise FileNotFoundError(f"配置文件不存在: {config_path}")
        
        with open(config_path, 'r', encoding='utf-8') as f:
            config_dict = yaml.safe_load(f)
        
        return ModelConfig.from_dict(config_dict)
    
    def save_config(self, config: ModelConfig, config_file: str) -> bool:
        """
        保存配置文件
        
        Args:
            config: 模型配置对象
            config_file: 配置文件路径
            
        Returns:
            是否保存成功
        """
        try:
            config_path = self.config_dir / config_file
            
            with open(config_path, 'w', encoding='utf-8') as f:
                yaml.dump(config.to_dict(), f, default_flow_style=False, allow_unicode=True)
            
            print(f"配置已保存到: {config_path}")
            return True
            
        except Exception as e:
            print(f"保存配置失败: {e}")
            return False
    
    def create_default_config(self, model_name: str, model_path: str) -> ModelConfig:
        """
        创建默认配置
        
        Args:
            model_name: 模型名称
            model_path: 模型路径
            
        Returns:
            默认配置对象
        """
        return ModelConfig(
            model_name=model_name,
            model_path=model_path
        )
    
    def get_torch_dtype(self, dtype_str: str) -> torch.dtype:
        """
        获取PyTorch数据类型
        
        Args:
            dtype_str: 数据类型字符串
            
        Returns:
            PyTorch数据类型
        """
        dtype_map = {
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "int8": torch.int8,
            "int16": torch.int16,
            "int32": torch.int32,
            "int64": torch.int64
        }
        
        return dtype_map.get(dtype_str, torch.float16)
    
    def validate_config(self, config: ModelConfig) -> bool:
        """
        验证配置有效性
        
        Args:
            config: 模型配置对象
            
        Returns:
            是否有效
        """
        # 检查必要字段
        if not config.model_name or not config.model_path:
            print("错误: 模型名称和路径不能为空")
            return False
        
        # 检查数值范围
        if config.temperature <= 0 or config.temperature > 2:
            print("错误: 温度参数应在0-2之间")
            return False
        
        if config.top_p <= 0 or config.top_p > 1:
            print("错误: top_p参数应在0-1之间")
            return False
        
        if config.learning_rate <= 0:
            print("错误: 学习率必须大于0")
            return False
        
        if config.batch_size <= 0:
            print("错误: 批次大小必须大于0")
            return False
        
        print("配置验证通过")
        return True
    
    def print_config(self, config: ModelConfig) -> None:
        """
        打印配置信息
        
        Args:
            config: 模型配置对象
        """
        print("=== 模型配置信息 ===")
        print(f"模型名称: {config.model_name}")
        print(f"模型路径: {config.model_path}")
        print(f"模型类型: {config.model_type}")
        print(f"设备映射: {config.device_map}")
        print(f"数据类型: {config.torch_dtype}")
        print(f"8位量化: {config.load_in_8bit}")
        print(f"4位量化: {config.load_in_4bit}")
        print(f"最大长度: {config.max_length}")
        print(f"温度参数: {config.temperature}")
        print(f"Top-P: {config.top_p}")
        print(f"Top-K: {config.top_k}")
        print(f"学习率: {config.learning_rate}")
        print(f"批次大小: {config.batch_size}")
        print(f"训练轮数: {config.num_epochs}")
        print(f"输出目录: {config.output_dir}")
