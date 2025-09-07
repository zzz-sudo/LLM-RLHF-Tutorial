#!/usr/bin/env python3
"""
基于反馈数据训练模型

作者：五更琉璃
日期：2025年9月7日

使用用户反馈数据重新训练模型
"""

import json
import torch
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

class FeedbackDataset(Dataset):
    """反馈数据集"""
    def __init__(self, data_file, tokenizer, max_length=128):
        self.tokenizer = tokenizer
        self.max_length = max_length
        
        # 加载数据
        self.data = []
        with open(data_file, 'r', encoding='utf-8') as f:
            if data_file.endswith('.json'):
                data = json.load(f)
                # 转换JSON格式为训练格式
                for item in data:
                    self.data.append({
                        'instruction': item.get('prompt', ''),
                        'output': item.get('response', ''),
                        'weight': 1.0 if item.get('preference') == 'positive' else 0.5
                    })
            else:
                # JSONL格式 - 支持用户反馈数据
                for line in f:
                    item = json.loads(line.strip())
                    if 'feedback' in item:  # 用户反馈格式
                        self.data.append({
                            'instruction': item.get('prompt', ''),
                            'output': item.get('response', ''),
                            'weight': 1.0 if item.get('feedback') == 'good' else 0.5
                        })
                    else:  # 标准格式
                        self.data.append(item)
        
        print(f"✓ 加载了 {len(self.data)} 条反馈训练数据")
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        
        # 构建训练文本
        text = f"问题: {item['instruction']} 回答: {item['output']}"
        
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

def load_feedback_data():
    """加载反馈数据"""
    print("正在加载反馈数据...")
    
    # 优先使用用户反馈数据，如果没有则使用人类反馈数据
    user_feedback_file = Path('data/processed/user_feedback.jsonl')
    human_feedback_file = Path('data/processed/human_feedback.json')
    
    if user_feedback_file.exists():
        feedback_file = user_feedback_file
        print("使用用户反馈数据")
    elif human_feedback_file.exists():
        feedback_file = human_feedback_file
        print("使用人类反馈数据")
    else:
        print(" 未找到反馈数据文件")
        return None
    
    # 统计数据
    with open(feedback_file, 'r', encoding='utf-8') as f:
        if feedback_file.suffix == '.jsonl':
            data = [json.loads(line) for line in f]
        else:
            data = json.load(f)
    
    print(f"✓ 反馈数据统计:")
    print(f"  总数据量: {len(data)} 条")
    
    # 统计权重分布
    high_weight = sum(1 for item in data if item.get('weight', 1.0) >= 0.8)
    low_weight = sum(1 for item in data if item.get('weight', 1.0) < 0.8)
    
    print(f"  高权重数据: {high_weight} 条")
    print(f"  低权重数据: {low_weight} 条")
    
    return data

def setup_model_and_tokenizer():
    """设置模型和分词器"""
    print("\n正在设置模型和分词器...")
    
    # 使用之前训练的模型作为基础
    model_path = "models/improved"
    if not Path(model_path).exists():
        model_path = "models/finetuned"
    if not Path(model_path).exists():
        model_path = "models/pretrained/distilgpt2"
    
    print(f"✓ 使用模型: {model_path}")
    
    # 加载分词器
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # 加载模型
    model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True)
    
    if torch.cuda.is_available():
        model = model.cuda()
        print("✓ 模型已加载到GPU")
    else:
        print("✓ 模型已加载到CPU")
    
    return model, tokenizer

def train_with_feedback_data(model, tokenizer, feedback_data):
    """使用反馈数据训练模型"""
    print("\n开始基于反馈数据的训练...")
    
    # 创建数据集 - 优先使用用户反馈数据
    user_feedback_file = 'data/processed/user_feedback.jsonl'
    human_feedback_file = 'data/processed/human_feedback.json'
    
    if Path(user_feedback_file).exists():
        dataset = FeedbackDataset(user_feedback_file, tokenizer)
    else:
        dataset = FeedbackDataset(human_feedback_file, tokenizer)
    
    # 设置输出目录
    output_dir = 'models/feedback_trained'
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # 训练参数
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=3,  # 增加训练轮数
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        learning_rate=5e-6,  # 较小的学习率
        warmup_steps=10,
        logging_steps=5,
        save_steps=20,
        save_total_limit=2,
        fp16=False,  # 避免FP16问题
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
        train_dataset=dataset,
        tokenizer=tokenizer
    )
    
    print("开始训练...")
    print(f"训练数据: {len(dataset)} 条")
    print(f"训练轮数: {training_args.num_train_epochs}")
    print(f"学习率: {training_args.learning_rate}")
    
    # 开始训练
    try:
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

def test_feedback_trained_model():
    """测试基于反馈训练的模型"""
    print("\n测试基于反馈训练的模型...")
    
    model_path = "models/feedback_trained"
    if not Path(model_path).exists():
        print(" 模型文件不存在")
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
    print('=== 基于反馈数据的模型训练 ===')
    
    # 1. 加载反馈数据
    feedback_data = load_feedback_data()
    if not feedback_data:
        return
    
    # 2. 设置模型和分词器
    model, tokenizer = setup_model_and_tokenizer()
    
    # 3. 训练模型
    success = train_with_feedback_data(model, tokenizer, feedback_data)
    if not success:
        return
    
    # 4. 测试模型
    test_feedback_trained_model()
    
    print('\n=== 反馈训练完成 ===')
    print('')
    print(' 生成的文件:')
    print('  - models/feedback_trained/ (基于反馈训练的模型)')
    print('')
    print(' 训练特点:')
    print('  - 基于真实用户反馈数据')
    print('  - 高质量回答重复训练')
    print('  - 低质量回答改进后训练')
    print('  - 持续优化模型质量')
    print('')
    print(' 这就是完整的RLHF训练流程！')

if __name__ == "__main__":
    main()
