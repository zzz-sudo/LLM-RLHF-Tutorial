"""
训练模块

作者：五更琉璃
日期：2025年9月7日

包含模型训练、微调和优化功能
"""

from .trainer import Trainer
from .data_collator import DataCollator
from .training_config import TrainingConfig

__all__ = [
    'Trainer',
    'DataCollator',
    'TrainingConfig'
]
