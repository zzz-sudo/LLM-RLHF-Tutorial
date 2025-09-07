#!/usr/bin/env python3
"""
模型训练脚本

作者：五更琉璃
日期：2025年9月7日

用于训练和微调大语言模型
"""

import sys
import os
from pathlib import Path
import argparse
import yaml

# 添加项目根目录到Python路径
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from src.model_utils import ModelLoader
from src.training import Trainer
from src.data_processing import DatasetManager, DataProcessor


def load_config(config_path: str) -> dict:
    """加载配置文件"""
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="训练大语言模型")
    parser.add_argument("--config", type=str, default="config/model_config.yaml", help="配置文件路径")
    parser.add_argument("--model_name", type=str, help="模型名称")
    parser.add_argument("--data_file", type=str, help="训练数据文件")
    parser.add_argument("--output_dir", type=str, help="输出目录")
    parser.add_argument("--epochs", type=int, help="训练轮数")
    parser.add_argument("--batch_size", type=int, help="批次大小")
    parser.add_argument("--learning_rate", type=float, help="学习率")
    
    args = parser.parse_args()
    
    # 加载配置
    config = load_config(args.config)
    
    # 命令行参数覆盖配置文件
    if args.model_name:
        config['model']['chinese']['name'] = args.model_name
    if args.data_file:
        config['data']['train_file'] = args.data_file
    if args.output_dir:
        config['training']['output_dir'] = args.output_dir
    if args.epochs:
        config['training']['num_epochs'] = args.epochs
    if args.batch_size:
        config['training']['batch_size'] = args.batch_size
    if args.learning_rate:
        config['training']['learning_rate'] = args.learning_rate
    
    print("=== 模型训练配置 ===")
    print(f"模型: {config['model']['chinese']['name']}")
    print(f"数据文件: {config['data']['train_file']}")
    print(f"输出目录: {config['training']['output_dir']}")
    print(f"训练轮数: {config['training']['num_epochs']}")
    print(f"批次大小: {config['training']['batch_size']}")
    print(f"学习率: {config['training']['learning_rate']}")
    
    # 创建模型加载器
    model_loader = ModelLoader()
    
    # 加载模型和分词器
    print("\\n正在加载模型...")
    model, tokenizer = model_loader.load_model_and_tokenizer(
        model_name=config['model']['chinese']['name'],
        **config['loading']
    )
    
    if model is None or tokenizer is None:
        print("模型加载失败！")
        return
    
    # 创建训练器
    trainer = Trainer(
        model=model,
        tokenizer=tokenizer,
        config=config
    )
    
    # 准备数据
    print("\\n正在准备训练数据...")
    train_dataset = trainer.prepare_dataset(config['data']['train_file'])
    
    if train_dataset is None:
        print("数据准备失败！")
        return
    
    # 开始训练
    print("\\n开始训练...")
    trainer.train(train_dataset)
    
    print("\\n训练完成！")


if __name__ == "__main__":
    main()
