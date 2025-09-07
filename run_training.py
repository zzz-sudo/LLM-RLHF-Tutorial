#!/usr/bin/env python3
"""
模型微调训练脚本

作者：五更琉璃
日期：2025年9月7日

实现大语言模型的微调训练
"""

import torch
import json
from pathlib import Path
from transformers import (
    AutoTokenizer, 
    AutoModelForCausalLM, 
    TrainingArguments, 
    Trainer,
    DataCollatorForLanguageModeling
)
from torch.utils.data import Dataset
import os

class TrainingDataset(Dataset):
    """训练数据集"""
    def __init__(self, data_file, tokenizer, max_length=128):
        self.tokenizer = tokenizer
        self.max_length = max_length
        
        # 加载数据
        self.data = []
        with open(data_file, 'r', encoding='utf-8') as f:
            for line in f:
                item = json.loads(line.strip())
                self.data.append(item)
        
        print(f"✓ 加载了 {len(self.data)} 条训练数据")
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        
        # 构建训练文本
        if 'instruction' in item and 'output' in item:
            text = f"问题: {item['instruction']} 回答: {item['output']}"
        else:
            text = item.get('text', '')
        
        # 编码
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': encoding['input_ids'].flatten()
        }

def load_model_and_tokenizer():
    """加载模型和分词器"""
    print("正在加载模型和分词器...")
    
    # 使用预训练模型
    model_path = "models/pretrained/distilgpt2"
    if not Path(model_path).exists():
        print(" 预训练模型不存在，请先运行数据处理模块")
        return None, None
    
    # 加载分词器
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # 加载模型
    model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True)
    
    if torch.cuda.is_available():
        model = model.cuda()
        print(" 模型已加载到GPU")
    else:
        print(" 模型已加载到CPU")
    
    return model, tokenizer

def train_model(model, tokenizer, train_data_file, val_data_file):
    """训练模型"""
    print("\n开始模型训练...")
    
    # 创建数据集
    train_dataset = TrainingDataset(train_data_file, tokenizer)
    val_dataset = TrainingDataset(val_data_file, tokenizer)
    
    # 设置输出目录
    output_dir = 'models/finetuned'
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # 训练参数
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=2,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=4,
        learning_rate=5e-5,
        warmup_steps=50,
        logging_steps=10,
        save_steps=100,
        eval_steps=100,
        save_total_limit=2,
        fp16=False,
        dataloader_pin_memory=False,
        report_to=None
    )
    
    # 数据整理器
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer, 
        mlm=False
    )
    
    # 创建训练器
    trainer = Trainer(
        model=model,
        args=training_args,
        data_collator=data_collator,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer
    )
    
    print(f"训练数据: {len(train_dataset)} 条")
    print(f"验证数据: {len(val_dataset)} 条")
    print(f"训练轮数: {training_args.num_train_epochs}")
    print(f"学习率: {training_args.learning_rate}")
    
    # 开始训练
    try:
        print("开始训练...")
        trainer.train()
        print(" 训练完成")
    except Exception as e:
        print(f" 训练出错: {e}")
        return False
    
    # 保存模型
    trainer.save_model()
    tokenizer.save_pretrained(output_dir)
    
    print(f" 模型已保存到: {output_dir}")
    return True

def test_trained_model():
    """测试训练后的模型"""
    print("\n测试训练后的模型...")
    
    model_path = "models/finetuned"
    if not Path(model_path).exists():
        print(" 训练模型不存在")
        return
    
    # 加载模型
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True)
    
    if torch.cuda.is_available():
        model = model.cuda()
    
    # 测试问题
    test_questions = [
        "什么是人工智能？",
        "机器学习是什么？",
        "深度学习使用什么技术？",
        "自然语言处理的应用有哪些？",
        "计算机视觉的作用是什么？"
    ]
    
    print("模型回答测试:")
    for i, question in enumerate(test_questions, 1):
        print(f"\n问题 {i}: {question}")
        
        # 生成回答
        prompt = f"问题: {question} 回答:"
        inputs = tokenizer.encode(prompt, return_tensors='pt')
        
        if torch.cuda.is_available():
            inputs = inputs.cuda()
        
        with torch.no_grad():
            outputs = model.generate(
                inputs,
                max_length=inputs.shape[1] + 50,
                num_return_sequences=1,
                temperature=0.7,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id
            )
        
        # 解码回答
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        answer = response.replace(prompt, "").strip()
        
        print(f"回答: {answer}")

def main():
    print('=== 模型微调训练 ===')
    
    # 检查数据文件
    train_data_file = 'data/processed/train.jsonl'
    val_data_file = 'data/processed/validation.jsonl'
    
    if not Path(train_data_file).exists():
        print(f" 训练数据文件不存在: {train_data_file}")
        print("请先运行数据处理模块")
        return
    
    if not Path(val_data_file).exists():
        print(f" 验证数据文件不存在: {val_data_file}")
        print("请先运行数据处理模块")
        return
    
    # 1. 加载模型和分词器
    model, tokenizer = load_model_and_tokenizer()
    if model is None:
        return
    
    # 2. 训练模型
    success = train_model(model, tokenizer, train_data_file, val_data_file)
    if not success:
        return
    
    # 3. 测试模型
    test_trained_model()
    
    print('\n=== 微调训练完成 ===')
    print('')
    print(' 生成的文件:')
    print('  - models/finetuned/ (微调后的模型)')
    print('')
    print(' 训练特点:')
    print('  - 基于预训练模型进行微调')
    print('  - 使用问答对数据进行训练')
    print('  - 包含训练和验证过程')
    print('  - 支持GPU加速训练')

if __name__ == "__main__":
    main()
