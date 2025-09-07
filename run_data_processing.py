#!/usr/bin/env python3
"""
数据处理脚本

作者：五更琉璃
日期：2025年9月7日

实现数据下载、清洗、预处理功能
"""

import json
import os
from pathlib import Path
import random

def create_sample_data():
    """创建示例训练数据"""
    print("正在创建示例训练数据...")
    
    # 创建目录
    Path('data/raw').mkdir(parents=True, exist_ok=True)
    Path('data/processed').mkdir(parents=True, exist_ok=True)
    
    # 示例问答数据
    qa_data = [
        {
            "instruction": "什么是人工智能？",
            "input": "",
            "output": "人工智能是计算机科学的一个分支，致力于创建能够执行通常需要人类智能的任务的系统。"
        },
        {
            "instruction": "机器学习是什么？",
            "input": "",
            "output": "机器学习是人工智能的一个子领域，通过算法让计算机从数据中学习模式，无需明确编程。"
        },
        {
            "instruction": "深度学习使用什么技术？",
            "input": "",
            "output": "深度学习使用多层神经网络来模拟人脑的工作方式，包括卷积神经网络、循环神经网络等。"
        },
        {
            "instruction": "自然语言处理的应用有哪些？",
            "input": "",
            "output": "自然语言处理的应用包括机器翻译、情感分析、文本摘要、问答系统、语音识别等。"
        },
        {
            "instruction": "计算机视觉的作用是什么？",
            "input": "",
            "output": "计算机视觉使机器能够识别和理解图像，在自动驾驶、医疗诊断、安防监控等领域有广泛应用。"
        },
        {
            "instruction": "什么是神经网络？",
            "input": "",
            "output": "神经网络是一种模仿生物神经系统的计算模型，由多个相互连接的节点组成，能够学习和识别模式。"
        },
        {
            "instruction": "强化学习的基本原理是什么？",
            "input": "",
            "output": "强化学习通过智能体与环境的交互，通过奖励信号来学习最优策略，实现目标最大化。"
        },
        {
            "instruction": "什么是大数据？",
            "input": "",
            "output": "大数据是指规模庞大、类型多样、处理速度快的数据集合，需要特殊的技术和工具来处理和分析。"
        },
        {
            "instruction": "云计算的优势有哪些？",
            "input": "",
            "output": "云计算的优势包括弹性扩展、成本节约、高可用性、易于维护、全球部署等。"
        },
        {
            "instruction": "什么是区块链技术？",
            "input": "",
            "output": "区块链是一种分布式账本技术，通过密码学方法确保数据的安全性和不可篡改性。"
        }
    ]
    
    # 扩展数据
    extended_data = []
    for _ in range(100):  # 生成1000条数据
        for item in qa_data:
            extended_data.append(item.copy())
    
    # 随机打乱
    random.shuffle(extended_data)
    
    # 分割数据
    train_data = extended_data[:800]  # 800条训练数据
    val_data = extended_data[800:900]  # 100条验证数据
    test_data = extended_data[900:1000]  # 100条测试数据
    
    # 保存数据
    def save_jsonl(data, filename):
        with open(filename, 'w', encoding='utf-8') as f:
            for item in data:
                f.write(json.dumps(item, ensure_ascii=False) + '\n')
    
    save_jsonl(train_data, 'data/processed/train.jsonl')
    save_jsonl(val_data, 'data/processed/validation.jsonl')
    save_jsonl(test_data, 'data/processed/test.jsonl')
    
    print(f"✓ 训练数据: {len(train_data)} 条")
    print(f"✓ 验证数据: {len(val_data)} 条")
    print(f"✓ 测试数据: {len(test_data)} 条")
    
    return train_data, val_data, test_data

def download_pretrained_model():
    """下载预训练模型"""
    print("\n正在下载预训练模型...")
    
    try:
        from transformers import AutoTokenizer, AutoModelForCausalLM
        
        model_name = "distilgpt2"
        model_path = "models/pretrained/distilgpt2"
        
        # 创建目录
        Path(model_path).mkdir(parents=True, exist_ok=True)
        
        print(f"正在下载 {model_name} 模型...")
        
        # 下载分词器
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        tokenizer.save_pretrained(model_path)
        
        # 下载模型
        model = AutoModelForCausalLM.from_pretrained(model_name)
        model.save_pretrained(model_path)
        
        print(f" 模型已保存到: {model_path}")
        return True
        
    except Exception as e:
        print(f" 模型下载失败: {e}")
        return False

def create_human_feedback_data():
    """创建人类反馈数据"""
    print("\n正在创建人类反馈数据...")
    
    feedback_data = []
    
    # 模拟人类反馈数据
    for i in range(32):
        feedback_data.append({
            "prompt": f"问题{i+1}: 什么是人工智能？",
            "response": f"这是关于人工智能的第{i+1}个回答示例。",
            "rating": random.uniform(0.3, 0.9),
            "preference": "positive" if random.random() > 0.3 else "negative"
        })
    
    # 保存反馈数据
    with open('data/processed/human_feedback.json', 'w', encoding='utf-8') as f:
        json.dump(feedback_data, f, ensure_ascii=False, indent=2)
    
    print(f"✓ 人类反馈数据: {len(feedback_data)} 条")
    return feedback_data

def main():
    print('=== 数据处理模块 ===')
    
    # 1. 创建示例训练数据
    train_data, val_data, test_data = create_sample_data()
    
    # 2. 下载预训练模型
    model_success = download_pretrained_model()
    
    # 3. 创建人类反馈数据
    feedback_data = create_human_feedback_data()
    
    print('\n=== 数据处理完成 ===')
    print('')
    print(' 生成的文件:')
    print('  - data/processed/train.jsonl (训练数据)')
    print('  - data/processed/validation.jsonl (验证数据)')
    print('  - data/processed/test.jsonl (测试数据)')
    print('  - data/processed/human_feedback.json (人类反馈数据)')
    if model_success:
        print('  - models/pretrained/distilgpt2/ (预训练模型)')
    print('')
    print(' 数据特点:')
    print('  - 1000条问答对训练数据')
    print('  - 包含人工智能相关主题')
    print('  - 支持微调训练')
    print('  - 包含人类反馈数据用于RLHF')

if __name__ == "__main__":
    main()
