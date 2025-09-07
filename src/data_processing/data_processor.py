"""
数据处理器

作者：五更琉璃
日期：2025年9月7日

负责数据的清洗、预处理和格式转换
"""

import json
import pandas as pd
from pathlib import Path
from typing import Dict, List, Any, Optional, Union
import re
from collections import Counter
import numpy as np


class DataProcessor:
    """数据处理器"""
    
    def __init__(self, dataset_manager):
        """
        初始化数据处理器
        
        Args:
            dataset_manager: 数据集管理器实例
        """
        self.dataset_manager = dataset_manager
    
    def convert_to_text_format(self, dataset: Any, output_filename: str) -> Path:
        """
        将数据集转换为纯文本格式
        
        Args:
            dataset: 数据集对象
            output_filename: 输出文件名
            
        Returns:
            保存的文件路径
        """
        texts = []
        
        for item in dataset:
            # 根据数据集结构提取文本
            if isinstance(item, dict):
                if 'sentence1' in item and 'sentence2' in item:
                    # 对于AFQMC这样的句子对数据集
                    text = f"句子1: {item['sentence1']}\n句子2: {item['sentence2']}\n标签: {item.get('label', 'N/A')}\n"
                elif 'text' in item:
                    # 对于包含text字段的数据集
                    text = item['text']
                elif 'content' in item:
                    # 对于包含content字段的数据集
                    text = item['content']
                else:
                    # 其他格式，转换为字符串
                    text = str(item)
            else:
                text = str(item)
            
            texts.append(text)
        
        # 保存为文本文件
        output_path = self.dataset_manager.processed_dir / output_filename
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write('\\n'.join(texts))
        
        print(f"文本数据已保存到: {output_path}")
        print(f"总文本数: {len(texts)}")
        
        return output_path
    
    def convert_to_jsonl(self, dataset: Any, output_filename: str) -> Path:
        """
        将数据集转换为JSONL格式
        
        Args:
            dataset: 数据集对象
            output_filename: 输出文件名
            
        Returns:
            保存的文件路径
        """
        output_path = self.dataset_manager.processed_dir / output_filename
        
        with open(output_path, 'w', encoding='utf-8') as f:
            for item in dataset:
                f.write(json.dumps(item, ensure_ascii=False) + '\\n')
        
        print(f"JSONL数据已保存到: {output_path}")
        print(f"总记录数: {len(dataset)}")
        
        return output_path
    
    def create_instruction_dataset(self, dataset: Any, output_filename: str, 
                                 task_type: str = "classification") -> Path:
        """
        创建指令格式的数据集
        
        Args:
            dataset: 数据集对象
            output_filename: 输出文件名
            task_type: 任务类型 (classification/qa/generation)
            
        Returns:
            保存的文件路径
        """
        instructions = []
        
        for item in dataset:
            if isinstance(item, dict):
                if task_type == "classification" and 'sentence1' in item and 'sentence2' in item:
                    # 分类任务
                    instruction = {
                        "instruction": "请判断以下两个句子的语义是否相似",
                        "input": f"句子1: {item['sentence1']}\\n句子2: {item['sentence2']}",
                        "output": "相似" if item.get('label', 0) == 1 else "不相似"
                    }
                    instructions.append(instruction)
                
                elif task_type == "qa" and 'question' in item and 'answer' in item:
                    # 问答任务
                    instruction = {
                        "instruction": "请回答以下问题",
                        "input": item['question'],
                        "output": item['answer']
                    }
                    instructions.append(instruction)
                
                elif task_type == "generation" and 'text' in item:
                    # 文本生成任务
                    instruction = {
                        "instruction": "请续写以下文本",
                        "input": item['text'][:100] + "...",  # 截取前100个字符
                        "output": item['text']
                    }
                    instructions.append(instruction)
        
        # 保存为JSONL格式
        output_path = self.dataset_manager.processed_dir / output_filename
        with open(output_path, 'w', encoding='utf-8') as f:
            for instruction in instructions:
                f.write(json.dumps(instruction, ensure_ascii=False) + '\\n')
        
        print(f"指令数据集已保存到: {output_path}")
        print(f"总指令数: {len(instructions)}")
        
        return output_path
    
    def clean_text(self, text: str) -> str:
        """
        清洗文本数据
        
        Args:
            text: 原始文本
            
        Returns:
            清洗后的文本
        """
        # 移除多余的空白字符
        text = re.sub(r'\s+', ' ', text)
        
        # 移除特殊字符（保留中文、英文、数字和基本标点）
        text = re.sub(r'[^\u4e00-\u9fff\w\s.,!?;:()\[\]{}"\'\-]', '', text)
        
        # 移除多余的标点符号
        text = re.sub(r'[.]{2,}', '...', text)
        text = re.sub(r'[!]{2,}', '!', text)
        text = re.sub(r'[?]{2,}', '?', text)
        
        # 移除首尾空白
        text = text.strip()
        
        return text
    
    def filter_by_length(self, dataset: Any, min_length: int = 10, 
                        max_length: int = 1000, text_field: str = 'text') -> List[Dict]:
        """
        根据长度过滤数据
        
        Args:
            dataset: 数据集
            min_length: 最小长度
            max_length: 最大长度
            text_field: 文本字段名
            
        Returns:
            过滤后的数据列表
        """
        filtered_data = []
        
        for item in dataset:
            if isinstance(item, dict):
                text = item.get(text_field, '')
            else:
                text = str(item)
            
            if min_length <= len(text) <= max_length:
                filtered_data.append(item)
        
        print(f"长度过滤完成: {len(dataset)} -> {len(filtered_data)}")
        print(f"过滤比例: {(len(dataset) - len(filtered_data)) / len(dataset) * 100:.1f}%")
        
        return filtered_data
    
    def remove_duplicates(self, dataset: Any, text_field: str = 'text') -> List[Dict]:
        """
        移除重复数据
        
        Args:
            dataset: 数据集
            text_field: 用于去重的文本字段
            
        Returns:
            去重后的数据列表
        """
        seen_texts = set()
        unique_data = []
        
        for item in dataset:
            if isinstance(item, dict):
                text = item.get(text_field, '')
            else:
                text = str(item)
            
            if text not in seen_texts:
                seen_texts.add(text)
                unique_data.append(item)
        
        print(f"去重完成: {len(dataset)} -> {len(unique_data)}")
        print(f"重复比例: {(len(dataset) - len(unique_data)) / len(dataset) * 100:.1f}%")
        
        return unique_data
    
    def analyze_dataset_quality(self, dataset: Any) -> Dict[str, Any]:
        """
        分析数据集质量
        
        Args:
            dataset: 数据集
            
        Returns:
            质量分析报告
        """
        print("=== 数据集质量分析 ===")
        
        # 基本统计
        total_count = len(dataset)
        print(f"总记录数: {total_count}")
        
        # 分析文本长度
        text_lengths = []
        empty_count = 0
        
        for item in dataset:
            if isinstance(item, dict):
                # 寻找文本字段
                text = None
                for field in ['text', 'content', 'sentence1', 'sentence2']:
                    if field in item and item[field]:
                        text = item[field]
                        break
                
                if not text:
                    empty_count += 1
                    continue
            else:
                text = str(item)
            
            text_lengths.append(len(text))
        
        if text_lengths:
            print(f"\\n文本长度统计:")
            print(f"  平均长度: {np.mean(text_lengths):.2f}")
            print(f"  中位数长度: {np.median(text_lengths):.2f}")
            print(f"  最大长度: {max(text_lengths)}")
            print(f"  最小长度: {min(text_lengths)}")
            print(f"  标准差: {np.std(text_lengths):.2f}")
        
        # 空值统计
        print(f"\\n空值记录数: {empty_count}")
        print(f"数据完整性: {(total_count - empty_count) / total_count * 100:.1f}%")
        
        # 标签分布（如果有的话）
        if total_count > 0 and isinstance(dataset[0], dict):
            label_fields = ['label', 'labels', 'category', 'class']
            for field in label_fields:
                if field in dataset[0]:
                    labels = [item.get(field) for item in dataset if item.get(field) is not None]
                    if labels:
                        label_counts = Counter(labels)
                        print(f"\\n{field} 分布:")
                        for label, count in label_counts.most_common(10):
                            print(f"  {label}: {count} ({count/len(labels)*100:.1f}%)")
                        break
        
        return {
            'total_count': total_count,
            'text_lengths': text_lengths,
            'empty_count': empty_count,
            'completeness': (total_count - empty_count) / total_count * 100
        }
    
    def create_training_data(self, dataset: Any, output_filename: str, 
                           task_type: str = "generation") -> Path:
        """
        创建训练数据
        
        Args:
            dataset: 数据集
            output_filename: 输出文件名
            task_type: 任务类型
            
        Returns:
            保存的文件路径
        """
        training_data = []
        
        for item in dataset:
            if task_type == "generation":
                # 文本生成任务
                if isinstance(item, dict):
                    text = item.get('text', str(item))
                else:
                    text = str(item)
                
                # 创建输入输出对
                if len(text) > 50:  # 只处理较长的文本
                    # 随机选择输入长度
                    input_length = min(50, len(text) // 2)
                    training_item = {
                        "input": text[:input_length],
                        "output": text[input_length:],
                        "full_text": text
                    }
                    training_data.append(training_item)
            
            elif task_type == "classification":
                # 分类任务
                if isinstance(item, dict) and 'sentence1' in item and 'sentence2' in item:
                    training_item = {
                        "text1": item['sentence1'],
                        "text2": item['sentence2'],
                        "label": item.get('label', 0)
                    }
                    training_data.append(training_item)
        
        # 保存训练数据
        output_path = self.dataset_manager.processed_dir / output_filename
        with open(output_path, 'w', encoding='utf-8') as f:
            for item in training_data:
                f.write(json.dumps(item, ensure_ascii=False) + '\\n')
        
        print(f"训练数据已保存到: {output_path}")
        print(f"训练样本数: {len(training_data)}")
        
        return output_path
