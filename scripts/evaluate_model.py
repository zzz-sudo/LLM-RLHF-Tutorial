#!/usr/bin/env python3
"""
模型评估脚本

作者：五更琉璃
日期：2025年9月7日

用于评估训练好的模型
"""

import sys
import os
from pathlib import Path
import argparse
import json

# 添加项目根目录到Python路径
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from src.evaluation import ModelEvaluator, MetricsCalculator
from src.model_utils import ModelLoader
from src.data_processing import DatasetManager


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="评估大语言模型")
    parser.add_argument("--model_path", type=str, required=True, help="模型路径")
    parser.add_argument("--test_data", type=str, required=True, help="测试数据文件")
    parser.add_argument("--output_file", type=str, default="evaluation_results.json", help="输出文件")
    parser.add_argument("--device", type=str, default="cuda", help="设备")
    parser.add_argument("--batch_size", type=int, default=8, help="批次大小")
    
    args = parser.parse_args()
    
    # 加载模型
    print("正在加载模型...")
    model_loader = ModelLoader()
    model, tokenizer = model_loader.load_model_and_tokenizer(
        model_name="custom",
        model_path=args.model_path
    )
    
    if model is None or tokenizer is None:
        print("模型加载失败！")
        return
    
    # 创建评估器
    evaluator = ModelEvaluator(model, tokenizer, args.device)
    
    # 加载测试数据
    print("正在加载测试数据...")
    dataset_manager = DatasetManager()
    
    # 根据文件类型加载数据
    test_data = {}
    if args.test_data.endswith('.jsonl'):
        with open(args.test_data, 'r', encoding='utf-8') as f:
            data = [json.loads(line) for line in f]
        
        # 提取不同类型的测试数据
        texts = []
        prompts = []
        classification_data = []
        qa_data = []
        
        for item in data:
            if 'text' in item:
                texts.append(item['text'])
            elif 'prompt' in item:
                prompts.append(item['prompt'])
            elif 'sentence1' in item and 'sentence2' in item:
                classification_data.append(item)
            elif 'question' in item and 'answer' in item:
                qa_data.append(item)
        
        if texts:
            test_data['texts'] = texts
        if prompts:
            test_data['prompts'] = prompts
        if classification_data:
            test_data['classification'] = classification_data
        if qa_data:
            test_data['qa'] = qa_data
    
    # 开始评估
    print("开始模型评估...")
    results = evaluator.comprehensive_evaluation(
        test_data=test_data,
        save_results=True,
        results_file=args.output_file
    )
    
    # 打印结果摘要
    print("\\n=== 评估结果摘要 ===")
    
    if "perplexity" in results:
        ppl = results["perplexity"]
        print(f"平均困惑度: {ppl['average_perplexity']:.2f}")
        print(f"中位数困惑度: {ppl['median_perplexity']:.2f}")
    
    if "generation_quality" in results:
        quality = results["generation_quality"]
        print(f"平均生成长度: {quality['avg_length']:.1f}")
        print(f"平均重复率: {quality['avg_repetition_rate']:.3f}")
        print(f"词汇多样性: {quality['vocabulary_diversity']:.3f}")
    
    if "classification" in results:
        cls = results["classification"]
        print(f"分类准确率: {cls['accuracy']:.3f}")
        print(f"F1分数: {cls['f1_score']:.3f}")
    
    if "qa" in results:
        qa = results["qa"]
        print(f"平均BLEU分数: {qa['avg_bleu_score']:.3f}")
    
    print(f"\\n详细结果已保存到: {args.output_file}")


if __name__ == "__main__":
    main()
