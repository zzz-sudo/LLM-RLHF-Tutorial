"""
模型训练器

作者：五更琉璃
日期：2025年9月7日

提供模型训练、微调和优化功能
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForCausalLM, 
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling
)
from transformers import get_linear_schedule_with_warmup
from datasets import Dataset
import json
from pathlib import Path
from typing import Dict, Any, List, Optional, Union
import numpy as np
from tqdm import tqdm
import wandb
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import logging


class ModelTrainer:
    """模型训练器"""
    
    def __init__(self, 
                 model: AutoModelForCausalLM,
                 tokenizer: AutoTokenizer,
                 config: Dict[str, Any]):
        """
        初始化训练器
        
        Args:
            model: 预训练模型
            tokenizer: 分词器
            config: 训练配置
        """
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        
        # 设置设备
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        
        # 设置日志
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
    
    def prepare_dataset(self, data_file: str) -> Optional[Dataset]:
        """
        准备训练数据集
        
        Args:
            data_file: 数据文件路径
            
        Returns:
            处理后的数据集
        """
        try:
            # 读取数据
            data = []
            with open(data_file, 'r', encoding='utf-8') as f:
                for line in f:
                    item = json.loads(line.strip())
                    data.append(item)
            
            self.logger.info(f"加载了 {len(data)} 条训练数据")
            
            # 处理数据
            processed_data = []
            for item in data:
                # 根据数据格式处理
                if 'instruction' in item and 'input' in item and 'output' in item:
                    # 指令格式数据
                    text = f"指令: {item['instruction']}\\n输入: {item['input']}\\n输出: {item['output']}"
                elif 'text' in item:
                    # 纯文本数据
                    text = item['text']
                elif 'sentence1' in item and 'sentence2' in item:
                    # 句子对数据
                    text = f"句子1: {item['sentence1']}\\n句子2: {item['sentence2']}\\n标签: {item.get('label', 'N/A')}"
                else:
                    # 其他格式
                    text = str(item)
                
                processed_data.append({"text": text})
            
            # 创建数据集
            dataset = Dataset.from_list(processed_data)
            
            # 分词
            def tokenize_function(examples):
                return self.tokenizer(
                    examples["text"],
                    truncation=True,
                    padding=False,
                    max_length=self.config.get("max_length", 512)
                )
            
            tokenized_dataset = dataset.map(
                tokenize_function,
                batched=True,
                remove_columns=dataset.column_names
            )
            
            self.logger.info(f"数据集处理完成，共 {len(tokenized_dataset)} 条记录")
            return tokenized_dataset
            
        except Exception as e:
            self.logger.error(f"准备数据集失败: {e}")
            return None
    
    def create_data_collator(self):
        """创建数据整理器"""
        return DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer,
            mlm=False,  # 使用因果语言建模
            pad_to_multiple_of=8
        )
    
    def compute_metrics(self, eval_pred):
        """
        计算评估指标
        
        Args:
            eval_pred: 评估预测结果
            
        Returns:
            指标字典
        """
        predictions, labels = eval_pred
        
        # 计算困惑度
        shift_logits = predictions[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        
        loss_fct = nn.CrossEntropyLoss()
        loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
        perplexity = torch.exp(loss).item()
        
        return {
            "perplexity": perplexity,
            "loss": loss.item()
        }
    
    def train(self, train_dataset: Dataset, eval_dataset: Optional[Dataset] = None):
        """
        开始训练
        
        Args:
            train_dataset: 训练数据集
            eval_dataset: 验证数据集
        """
        # 创建训练参数
        training_args = TrainingArguments(
            output_dir=self.config["output_dir"],
            num_train_epochs=self.config["num_epochs"],
            per_device_train_batch_size=self.config["batch_size"],
            per_device_eval_batch_size=self.config["batch_size"],
            gradient_accumulation_steps=self.config.get("gradient_accumulation_steps", 1),
            learning_rate=self.config["learning_rate"],
            weight_decay=self.config.get("weight_decay", 0.01),
            warmup_steps=self.config.get("warmup_steps", 100),
            logging_steps=self.config.get("logging_steps", 100),
            save_steps=self.config.get("save_steps", 500),
            eval_steps=self.config.get("eval_steps", 500),
            evaluation_strategy="steps" if eval_dataset else "no",
            save_strategy="steps",
            load_best_model_at_end=True if eval_dataset else False,
            metric_for_best_model="perplexity" if eval_dataset else None,
            greater_is_better=False if eval_dataset else None,
            fp16=self.config.get("fp16", True),
            dataloader_pin_memory=True,
            remove_unused_columns=False,
            report_to="wandb" if self.config.get("use_wandb", False) else None,
        )
        
        # 创建数据整理器
        data_collator = self.create_data_collator()
        
        # 创建训练器
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            data_collator=data_collator,
            compute_metrics=self.compute_metrics if eval_dataset else None,
        )
        
        # 开始训练
        self.logger.info("开始训练...")
        trainer.train()
        
        # 保存模型
        trainer.save_model()
        self.tokenizer.save_pretrained(self.config["output_dir"])
        
        self.logger.info(f"训练完成，模型已保存到: {self.config['output_dir']}")
    
    def fine_tune_with_lora(self, train_dataset: Dataset, eval_dataset: Optional[Dataset] = None):
        """
        使用LoRA进行微调
        
        Args:
            train_dataset: 训练数据集
            eval_dataset: 验证数据集
        """
        try:
            from peft import LoraConfig, get_peft_model, TaskType
            
            # LoRA配置
            lora_config = LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                inference_mode=False,
                r=16,  # LoRA秩
                lora_alpha=32,  # LoRA缩放参数
                lora_dropout=0.1,  # LoRA dropout
                target_modules=["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
            )
            
            # 应用LoRA
            model = get_peft_model(self.model, lora_config)
            model.print_trainable_parameters()
            
            # 更新模型
            self.model = model
            
            # 正常训练
            self.train(train_dataset, eval_dataset)
            
        except ImportError:
            self.logger.error("LoRA需要安装peft库: pip install peft")
            raise
    
    def evaluate_model(self, eval_dataset: Dataset) -> Dict[str, float]:
        """
        评估模型
        
        Args:
            eval_dataset: 评估数据集
            
        Returns:
            评估指标
        """
        self.model.eval()
        
        total_loss = 0
        total_tokens = 0
        
        with torch.no_grad():
            for batch in tqdm(eval_dataset, desc="评估中"):
                # 这里需要根据实际的数据格式进行调整
                # 简化版本，实际使用时需要更复杂的处理
                pass
        
        avg_loss = total_loss / total_tokens if total_tokens > 0 else 0
        perplexity = torch.exp(torch.tensor(avg_loss)).item()
        
        return {
            "loss": avg_loss,
            "perplexity": perplexity
        }
    
    def generate_sample(self, prompt: str, max_length: int = 100) -> str:
        """
        生成样本文本
        
        Args:
            prompt: 输入提示
            max_length: 最大生成长度
            
        Returns:
            生成的文本
        """
        self.model.eval()
        
        inputs = self.tokenizer.encode(prompt, return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                inputs,
                max_length=max_length,
                temperature=0.7,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id
            )
        
        generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return generated_text[len(prompt):]  # 移除输入部分


class DataCollator:
    """数据整理器"""
    
    def __init__(self, tokenizer: AutoTokenizer, max_length: int = 512):
        """
        初始化数据整理器
        
        Args:
            tokenizer: 分词器
            max_length: 最大长度
        """
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        """
        整理批次数据
        
        Args:
            features: 特征列表
            
        Returns:
            整理后的批次数据
        """
        # 获取最大长度
        max_length = min(
            max(len(f["input_ids"]) for f in features),
            self.max_length
        )
        
        # 填充到相同长度
        batch = {}
        for key in features[0].keys():
            batch[key] = []
            for feature in features:
                value = feature[key]
                if key == "input_ids":
                    # 截断或填充
                    if len(value) > max_length:
                        value = value[:max_length]
                    else:
                        value = value + [self.tokenizer.pad_token_id] * (max_length - len(value))
                elif key == "attention_mask":
                    if len(value) > max_length:
                        value = value[:max_length]
                    else:
                        value = value + [0] * (max_length - len(value))
                
                batch[key].append(value)
        
        # 转换为张量
        for key in batch:
            batch[key] = torch.tensor(batch[key])
        
        return batch


class TrainingConfig:
    """训练配置类"""
    
    def __init__(self, config_dict: Dict[str, Any]):
        """
        初始化训练配置
        
        Args:
            config_dict: 配置字典
        """
        self.config = config_dict
    
    def get(self, key: str, default: Any = None) -> Any:
        """获取配置值"""
        return self.config.get(key, default)
    
    def update(self, updates: Dict[str, Any]) -> None:
        """更新配置"""
        self.config.update(updates)
    
    def save(self, filepath: str) -> None:
        """保存配置"""
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(self.config, f, ensure_ascii=False, indent=2)
    
    @classmethod
    def load(cls, filepath: str) -> "TrainingConfig":
        """加载配置"""
        with open(filepath, 'r', encoding='utf-8') as f:
            config = json.load(f)
        return cls(config)
