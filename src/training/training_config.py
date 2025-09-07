"""
训练配置管理

作者：五更琉璃
日期：2025年9月7日

提供训练配置和参数管理功能
"""

from dataclasses import dataclass, field
from typing import Dict, Any, Optional, List, Union
import json
import yaml
from pathlib import Path


@dataclass
class TrainingConfig:
    """训练配置类"""
    
    # 基础配置
    model_name: str = ""
    output_dir: str = "models/finetuned"
    logging_dir: str = "logs"
    
    # 训练参数
    num_epochs: int = 3
    batch_size: int = 4
    gradient_accumulation_steps: int = 4
    learning_rate: float = 5e-5
    weight_decay: float = 0.01
    warmup_steps: int = 100
    max_grad_norm: float = 1.0
    
    # 优化器配置
    optimizer: str = "adamw"
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_epsilon: float = 1e-8
    
    # 学习率调度
    lr_scheduler: str = "cosine"
    num_warmup_steps: int = 100
    
    # 保存和评估
    save_steps: int = 500
    eval_steps: int = 500
    logging_steps: int = 100
    evaluation_strategy: str = "steps"
    save_strategy: str = "steps"
    load_best_model_at_end: bool = True
    
    # 数据配置
    max_length: int = 512
    padding: str = "max_length"
    truncation: bool = True
    
    # 硬件配置
    fp16: bool = True
    bf16: bool = False
    dataloader_pin_memory: bool = True
    dataloader_num_workers: int = 4
    
    # 其他配置
    seed: int = 42
    use_wandb: bool = False
    wandb_project: str = "llm-training"
    remove_unused_columns: bool = False
    
    # 自定义配置
    custom_config: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "model_name": self.model_name,
            "output_dir": self.output_dir,
            "logging_dir": self.logging_dir,
            "num_epochs": self.num_epochs,
            "batch_size": self.batch_size,
            "gradient_accumulation_steps": self.gradient_accumulation_steps,
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "warmup_steps": self.warmup_steps,
            "max_grad_norm": self.max_grad_norm,
            "optimizer": self.optimizer,
            "adam_beta1": self.adam_beta1,
            "adam_beta2": self.adam_beta2,
            "adam_epsilon": self.adam_epsilon,
            "lr_scheduler": self.lr_scheduler,
            "num_warmup_steps": self.num_warmup_steps,
            "save_steps": self.save_steps,
            "eval_steps": self.eval_steps,
            "logging_steps": self.logging_steps,
            "evaluation_strategy": self.evaluation_strategy,
            "save_strategy": self.save_strategy,
            "load_best_model_at_end": self.load_best_model_at_end,
            "max_length": self.max_length,
            "padding": self.padding,
            "truncation": self.truncation,
            "fp16": self.fp16,
            "bf16": self.bf16,
            "dataloader_pin_memory": self.dataloader_pin_memory,
            "dataloader_num_workers": self.dataloader_num_workers,
            "seed": self.seed,
            "use_wandb": self.use_wandb,
            "wandb_project": self.wandb_project,
            "remove_unused_columns": self.remove_unused_columns,
            "custom_config": self.custom_config
        }
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> "TrainingConfig":
        """从字典创建配置"""
        return cls(**config_dict)
    
    def save(self, filepath: Union[str, Path]) -> None:
        """保存配置到文件"""
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        config_dict = self.to_dict()
        
        if filepath.suffix == ".json":
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(config_dict, f, ensure_ascii=False, indent=2)
        elif filepath.suffix in [".yaml", ".yml"]:
            with open(filepath, 'w', encoding='utf-8') as f:
                yaml.dump(config_dict, f, default_flow_style=False, allow_unicode=True)
        else:
            raise ValueError(f"不支持的配置文件格式: {filepath.suffix}")
    
    @classmethod
    def load(cls, filepath: Union[str, Path]) -> "TrainingConfig":
        """从文件加载配置"""
        filepath = Path(filepath)
        
        if not filepath.exists():
            raise FileNotFoundError(f"配置文件不存在: {filepath}")
        
        if filepath.suffix == ".json":
            with open(filepath, 'r', encoding='utf-8') as f:
                config_dict = json.load(f)
        elif filepath.suffix in [".yaml", ".yml"]:
            with open(filepath, 'r', encoding='utf-8') as f:
                config_dict = yaml.safe_load(f)
        else:
            raise ValueError(f"不支持的配置文件格式: {filepath.suffix}")
        
        return cls.from_dict(config_dict)
    
    def update(self, updates: Dict[str, Any]) -> None:
        """更新配置"""
        for key, value in updates.items():
            if hasattr(self, key):
                setattr(self, key, value)
            else:
                self.custom_config[key] = value
    
    def get(self, key: str, default: Any = None) -> Any:
        """获取配置值"""
        if hasattr(self, key):
            return getattr(self, key)
        else:
            return self.custom_config.get(key, default)
    
    def validate(self) -> List[str]:
        """
        验证配置有效性
        
        Returns:
            错误信息列表
        """
        errors = []
        
        # 检查必要字段
        if not self.model_name:
            errors.append("模型名称不能为空")
        
        if not self.output_dir:
            errors.append("输出目录不能为空")
        
        # 检查数值范围
        if self.num_epochs <= 0:
            errors.append("训练轮数必须大于0")
        
        if self.batch_size <= 0:
            errors.append("批次大小必须大于0")
        
        if self.learning_rate <= 0:
            errors.append("学习率必须大于0")
        
        if self.max_length <= 0:
            errors.append("最大长度必须大于0")
        
        # 检查优化器
        valid_optimizers = ["adamw", "adam", "sgd", "adafactor"]
        if self.optimizer not in valid_optimizers:
            errors.append(f"不支持的优化器: {self.optimizer}")
        
        # 检查学习率调度器
        valid_schedulers = ["linear", "cosine", "constant", "constant_with_warmup"]
        if self.lr_scheduler not in valid_schedulers:
            errors.append(f"不支持的学习率调度器: {self.lr_scheduler}")
        
        return errors
    
    def print_config(self) -> None:
        """打印配置信息"""
        print("=== 训练配置 ===")
        print(f"模型名称: {self.model_name}")
        print(f"输出目录: {self.output_dir}")
        print(f"训练轮数: {self.num_epochs}")
        print(f"批次大小: {self.batch_size}")
        print(f"梯度累积步数: {self.gradient_accumulation_steps}")
        print(f"学习率: {self.learning_rate}")
        print(f"权重衰减: {self.weight_decay}")
        print(f"预热步数: {self.warmup_steps}")
        print(f"最大梯度范数: {self.max_grad_norm}")
        print(f"优化器: {self.optimizer}")
        print(f"学习率调度器: {self.lr_scheduler}")
        print(f"最大长度: {self.max_length}")
        print(f"混合精度: {self.fp16}")
        print(f"使用WandB: {self.use_wandb}")
        if self.custom_config:
            print("自定义配置:")
            for key, value in self.custom_config.items():
                print(f"  {key}: {value}")


class ConfigManager:
    """配置管理器"""
    
    def __init__(self, config_dir: str = "config"):
        """
        初始化配置管理器
        
        Args:
            config_dir: 配置目录
        """
        self.config_dir = Path(config_dir)
        self.config_dir.mkdir(parents=True, exist_ok=True)
    
    def create_default_config(self, model_name: str) -> TrainingConfig:
        """
        创建默认配置
        
        Args:
            model_name: 模型名称
            
        Returns:
            默认训练配置
        """
        return TrainingConfig(
            model_name=model_name,
            output_dir=f"models/finetuned/{model_name}",
            logging_dir=f"logs/{model_name}"
        )
    
    def create_config_for_model_size(self, 
                                   model_name: str, 
                                   model_size: str) -> TrainingConfig:
        """
        根据模型大小创建配置
        
        Args:
            model_name: 模型名称
            model_size: 模型大小 (small/medium/large)
            
        Returns:
            训练配置
        """
        configs = {
            "small": {
                "batch_size": 8,
                "gradient_accumulation_steps": 2,
                "learning_rate": 1e-4,
                "max_length": 256
            },
            "medium": {
                "batch_size": 4,
                "gradient_accumulation_steps": 4,
                "learning_rate": 5e-5,
                "max_length": 512
            },
            "large": {
                "batch_size": 2,
                "gradient_accumulation_steps": 8,
                "learning_rate": 2e-5,
                "max_length": 1024
            }
        }
        
        config = self.create_default_config(model_name)
        config.update(configs.get(model_size, configs["medium"]))
        
        return config
    
    def save_config(self, config: TrainingConfig, filename: str) -> None:
        """
        保存配置
        
        Args:
            config: 训练配置
            filename: 文件名
        """
        filepath = self.config_dir / filename
        config.save(filepath)
    
    def load_config(self, filename: str) -> TrainingConfig:
        """
        加载配置
        
        Args:
            filename: 文件名
            
        Returns:
            训练配置
        """
        filepath = self.config_dir / filename
        return TrainingConfig.load(filepath)
    
    def list_configs(self) -> List[str]:
        """
        列出所有配置文件
        
        Returns:
            配置文件列表
        """
        config_files = []
        for file in self.config_dir.glob("*.json"):
            config_files.append(file.stem)
        for file in self.config_dir.glob("*.yaml"):
            config_files.append(file.stem)
        for file in self.config_dir.glob("*.yml"):
            config_files.append(file.stem)
        
        return config_files
