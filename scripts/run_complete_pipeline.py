#!/usr/bin/env python3
"""
完整流程运行脚本

作者：五更琉璃
日期：2025年9月7日

运行从数据准备到模型部署的完整流程
"""

import sys
import os
from pathlib import Path
import argparse
import json
import yaml

# 添加项目根目录到Python路径
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from src.data_processing import DatasetManager, DataProcessor
from src.model_utils import ModelLoader
from src.training import ModelTrainer
from src.rlhf import RLHFPipeline
from src.evaluation import ModelEvaluator, ModelDeployment


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="运行完整的大语言模型训练流程")
    parser.add_argument("--config", type=str, default="config/model_config.yaml", help="配置文件")
    parser.add_argument("--dataset", type=str, help="数据集名称")
    parser.add_argument("--model_name", type=str, help="模型名称")
    parser.add_argument("--output_dir", type=str, default="models/final", help="输出目录")
    parser.add_argument("--skip_training", action="store_true", help="跳过训练步骤")
    parser.add_argument("--skip_rlhf", action="store_true", help="跳过RLHF步骤")
    parser.add_argument("--deploy", action="store_true", help="训练完成后部署模型")
    
    args = parser.parse_args()
    
    # 加载配置
    with open(args.config, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # 命令行参数覆盖配置
    if args.dataset:
        config['data']['dataset_name'] = args.dataset
    if args.model_name:
        config['model']['chinese']['name'] = args.model_name
    
    print("=== 大语言模型完整训练流程 ===")
    print(f"数据集: {config['data'].get('dataset_name', 'N/A')}")
    print(f"模型: {config['model']['chinese']['name']}")
    print(f"输出目录: {args.output_dir}")
    
    # 1. 数据准备
    print("\\n=== 步骤1: 数据准备 ===")
    dataset_manager = DatasetManager()
    
    # 下载数据集
    if config['data'].get('dataset_name'):
        dataset = dataset_manager.download_huggingface_dataset(
            dataset_name=config['data']['dataset_name'],
            subset=config['data'].get('subset'),
            split="train"
        )
        
        if dataset is None:
            print("数据集下载失败！")
            return
        
        # 处理数据
        processor = DataProcessor(dataset_manager)
        processed_data = processor.create_instruction_dataset(
            dataset, 
            "processed_data.jsonl"
        )
        
        # 创建训练/验证/测试分割
        splits = dataset_manager.create_dataset_split(dataset)
        
        # 保存分割数据
        for split_name, split_data in splits.items():
            split_file = f"data/processed/{split_name}.jsonl"
            dataset_manager.save_processed_dataset(split_data, split_file)
            print(f"{split_name}集已保存: {split_file}")
    
    # 2. 模型加载
    print("\\n=== 步骤2: 模型加载 ===")
    model_loader = ModelLoader()
    model, tokenizer = model_loader.load_model_and_tokenizer(
        model_name=config['model']['chinese']['name'],
        **config['loading']
    )
    
    if model is None or tokenizer is None:
        print("模型加载失败！")
        return
    
    print("模型加载成功")
    
    # 3. 微调训练
    if not args.skip_training:
        print("\\n=== 步骤3: 微调训练 ===")
        
        trainer = ModelTrainer(model, tokenizer, config['training'])
        
        # 准备训练数据
        train_dataset = trainer.prepare_dataset("data/processed/train.jsonl")
        val_dataset = trainer.prepare_dataset("data/processed/validation.jsonl")
        
        if train_dataset is None:
            print("训练数据准备失败！")
            return
        
        # 开始训练
        trainer.train(train_dataset, val_dataset)
        
        # 保存微调后的模型
        model_save_path = f"{args.output_dir}/finetuned"
        trainer.save_model(model, tokenizer, model_save_path)
        print(f"微调模型已保存到: {model_save_path}")
    
    # 4. RLHF训练
    if not args.skip_rlhf:
        print("\\n=== 步骤4: RLHF训练 ===")
        
        # 创建RLHF流程
        rlhf_pipeline = RLHFPipeline(
            model_name=config['model']['chinese']['name'],
            reward_model_name=config['model']['chinese']['name'],
            config=config.get('rlhf', {})
        )
        
        # 准备训练提示
        train_prompts = [
            "请介绍一下人工智能的发展历史",
            "如何学习编程？",
            "什么是机器学习？",
            "请解释一下深度学习的基本概念",
            "如何提高工作效率？"
        ]
        
        test_prompts = [
            "请写一首关于春天的诗",
            "解释一下量子计算的基本原理",
            "如何保持健康的生活方式？"
        ]
        
        # 运行RLHF流程
        rlhf_results = rlhf_pipeline.run_complete_pipeline(
            prompts=train_prompts,
            test_prompts=test_prompts,
            num_iterations=20  # 减少迭代次数以节省时间
        )
        
        print("RLHF训练完成")
    
    # 5. 模型评估
    print("\\n=== 步骤5: 模型评估 ===")
    
    # 加载最终模型
    final_model_path = f"{args.output_dir}/finetuned"
    if not args.skip_rlhf:
        final_model_path = f"{args.output_dir}/rlhf_final"
    
    final_model, final_tokenizer = model_loader.load_model_and_tokenizer(
        model_name="custom",
        model_path=final_model_path
    )
    
    if final_model is not None and final_tokenizer is not None:
        # 创建评估器
        evaluator = ModelEvaluator(final_model, final_tokenizer)
        
        # 准备测试数据
        test_data = {
            "texts": ["这是一个测试文本", "另一个测试文本"],
            "prompts": ["请介绍一下", "请解释一下"]
        }
        
        # 评估模型
        eval_results = evaluator.comprehensive_evaluation(
            test_data=test_data,
            save_results=True,
            results_file=f"{args.output_dir}/evaluation_results.json"
        )
        
        print("模型评估完成")
        
        # 6. 模型部署
        if args.deploy:
            print("\\n=== 步骤6: 模型部署 ===")
            
            deployment = ModelDeployment(
                model_path=final_model_path,
                device="cuda" if config['loading'].get('device_map') == 'auto' else 'cpu'
            )
            
            print("模型部署配置完成")
            print("使用以下命令启动服务:")
            print(f"python scripts/deploy_model.py --model_path {final_model_path} --mode both")
    
    print("\\n=== 完整流程执行完成 ===")
    print(f"所有结果已保存到: {args.output_dir}")


if __name__ == "__main__":
    main()
