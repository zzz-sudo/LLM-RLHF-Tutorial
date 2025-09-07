"""
模型评估器

作者：五更琉璃
日期：2025年9月7日

提供模型评估和测试功能
"""

import torch
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer
from typing import List, Dict, Any, Optional, Union
import json
from pathlib import Path
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import time


class ModelEvaluator:
    """模型评估器"""
    
    def __init__(self, 
                 model: AutoModelForCausalLM,
                 tokenizer: AutoTokenizer,
                 device: str = "cuda"):
        """
        初始化评估器
        
        Args:
            model: 要评估的模型
            tokenizer: 分词器
            device: 设备
        """
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        
        # 设置模型为评估模式
        self.model.eval()
        self.model.to(device)
    
    def evaluate_perplexity(self, 
                           texts: List[str],
                           batch_size: int = 8) -> Dict[str, float]:
        """
        评估困惑度
        
        Args:
            texts: 文本列表
            batch_size: 批次大小
            
        Returns:
            困惑度统计信息
        """
        print("计算困惑度...")
        
        total_loss = 0
        total_tokens = 0
        perplexities = []
        
        for i in tqdm(range(0, len(texts), batch_size), desc="评估困惑度"):
            batch_texts = texts[i:i + batch_size]
            
            # 编码文本
            inputs = self.tokenizer(
                batch_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512
            ).to(self.device)
            
            # 计算损失
            with torch.no_grad():
                outputs = self.model(**inputs, labels=inputs["input_ids"])
                loss = outputs.loss
                
                # 计算每个样本的困惑度
                for j in range(len(batch_texts)):
                    # 获取有效token数量（排除padding）
                    valid_tokens = inputs["attention_mask"][j].sum().item()
                    sample_loss = loss.item() * valid_tokens
                    sample_perplexity = np.exp(sample_loss / valid_tokens)
                    perplexities.append(sample_perplexity)
                
                total_loss += loss.item() * inputs["input_ids"].numel()
                total_tokens += inputs["input_ids"].numel()
        
        # 计算平均困惑度
        avg_loss = total_loss / total_tokens
        avg_perplexity = np.exp(avg_loss)
        
        return {
            "average_perplexity": avg_perplexity,
            "median_perplexity": np.median(perplexities),
            "std_perplexity": np.std(perplexities),
            "min_perplexity": np.min(perplexities),
            "max_perplexity": np.max(perplexities),
            "perplexities": perplexities
        }
    
    def evaluate_generation_quality(self, 
                                   prompts: List[str],
                                   max_length: int = 100,
                                   num_samples: int = 1) -> Dict[str, Any]:
        """
        评估生成质量
        
        Args:
            prompts: 输入提示列表
            max_length: 最大生成长度
            num_samples: 每个提示的生成样本数
            
        Returns:
            生成质量评估结果
        """
        print("评估生成质量...")
        
        all_generated_texts = []
        generation_times = []
        
        for prompt in tqdm(prompts, desc="生成文本"):
            start_time = time.time()
            
            # 生成文本
            generated_texts = self._generate_texts(
                prompt, 
                max_length=max_length, 
                num_samples=num_samples
            )
            
            generation_time = time.time() - start_time
            generation_times.append(generation_time)
            
            all_generated_texts.extend(generated_texts)
        
        # 计算质量指标
        quality_metrics = self._calculate_quality_metrics(all_generated_texts)
        
        return {
            "generated_texts": all_generated_texts,
            "avg_generation_time": np.mean(generation_times),
            "total_generation_time": np.sum(generation_times),
            **quality_metrics
        }
    
    def _generate_texts(self, 
                       prompt: str, 
                       max_length: int = 100,
                       num_samples: int = 1) -> List[str]:
        """生成文本"""
        inputs = self.tokenizer.encode(prompt, return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                inputs,
                max_length=max_length,
                num_return_sequences=num_samples,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                pad_token_id=self.tokenizer.eos_token_id
            )
        
        generated_texts = []
        for output in outputs:
            generated_text = self.tokenizer.decode(
                output[inputs.shape[1]:], 
                skip_special_tokens=True
            )
            generated_texts.append(generated_text)
        
        return generated_texts
    
    def _calculate_quality_metrics(self, texts: List[str]) -> Dict[str, float]:
        """计算质量指标"""
        if not texts:
            return {}
        
        # 长度统计
        lengths = [len(text.split()) for text in texts]
        
        # 重复率计算
        repetition_rates = []
        for text in texts:
            words = text.split()
            if len(words) < 2:
                repetition_rates.append(0.0)
                continue
            
            # 计算2-gram重复率
            bigrams = [tuple(words[i:i+2]) for i in range(len(words)-1)]
            unique_bigrams = set(bigrams)
            repetition_rate = 1 - len(unique_bigrams) / len(bigrams) if bigrams else 0
            repetition_rates.append(repetition_rate)
        
        # 多样性计算（基于词汇多样性）
        all_words = []
        for text in texts:
            all_words.extend(text.split())
        
        unique_words = set(all_words)
        vocabulary_diversity = len(unique_words) / len(all_words) if all_words else 0
        
        return {
            "avg_length": np.mean(lengths),
            "std_length": np.std(lengths),
            "avg_repetition_rate": np.mean(repetition_rates),
            "std_repetition_rate": np.std(repetition_rates),
            "vocabulary_diversity": vocabulary_diversity,
            "unique_words": len(unique_words),
            "total_words": len(all_words)
        }
    
    def evaluate_classification(self, 
                               test_data: List[Dict[str, Any]],
                               label_mapping: Optional[Dict[str, int]] = None) -> Dict[str, float]:
        """
        评估分类任务
        
        Args:
            test_data: 测试数据
            label_mapping: 标签映射
            
        Returns:
            分类评估结果
        """
        print("评估分类任务...")
        
        predictions = []
        true_labels = []
        
        for item in tqdm(test_data, desc="分类评估"):
            # 获取文本和标签
            if "text" in item:
                text = item["text"]
            elif "sentence1" in item and "sentence2" in item:
                text = f"句子1: {item['sentence1']}\\n句子2: {item['sentence2']}"
            else:
                continue
            
            true_label = item.get("label", 0)
            if isinstance(true_label, str) and label_mapping:
                true_label = label_mapping.get(true_label, 0)
            
            # 生成预测
            prediction = self._classify_text(text)
            predictions.append(prediction)
            true_labels.append(true_label)
        
        # 计算指标
        accuracy = accuracy_score(true_labels, predictions)
        precision, recall, f1, _ = precision_recall_fscore_support(
            true_labels, predictions, average='weighted'
        )
        
        return {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "predictions": predictions,
            "true_labels": true_labels
        }
    
    def _classify_text(self, text: str) -> int:
        """分类文本（简化版本）"""
        # 这里使用简单的关键词匹配作为示例
        # 实际应用中应该使用更复杂的分类方法
        
        positive_keywords = ["好", "棒", "优秀", "满意", "喜欢", "推荐"]
        negative_keywords = ["差", "坏", "糟糕", "不满意", "讨厌", "不推荐"]
        
        text_lower = text.lower()
        
        positive_count = sum(1 for word in positive_keywords if word in text_lower)
        negative_count = sum(1 for word in negative_keywords if word in text_lower)
        
        if positive_count > negative_count:
            return 1
        elif negative_count > positive_count:
            return 0
        else:
            return 0  # 默认标签
    
    def evaluate_qa_task(self, 
                        qa_data: List[Dict[str, str]]) -> Dict[str, Any]:
        """
        评估问答任务
        
        Args:
            qa_data: 问答数据 [{"question": "...", "answer": "..."}]
            
        Returns:
            问答评估结果
        """
        print("评估问答任务...")
        
        generated_answers = []
        reference_answers = []
        
        for item in tqdm(qa_data, desc="问答评估"):
            question = item["question"]
            reference_answer = item["answer"]
            
            # 生成答案
            prompt = f"问题: {question}\\n答案: "
            generated_answer = self._generate_texts(prompt, max_length=200, num_samples=1)[0]
            
            generated_answers.append(generated_answer)
            reference_answers.append(reference_answer)
        
        # 计算BLEU分数（简化版本）
        bleu_scores = self._calculate_bleu_scores(generated_answers, reference_answers)
        
        return {
            "generated_answers": generated_answers,
            "reference_answers": reference_answers,
            "avg_bleu_score": np.mean(bleu_scores),
            "bleu_scores": bleu_scores
        }
    
    def _calculate_bleu_scores(self, 
                              generated: List[str], 
                              references: List[str]) -> List[float]:
        """计算BLEU分数（简化版本）"""
        # 这里使用简单的n-gram重叠作为BLEU的近似
        # 实际应用中应该使用标准的BLEU计算库
        
        bleu_scores = []
        
        for gen, ref in zip(generated, references):
            gen_words = gen.split()
            ref_words = ref.split()
            
            if not gen_words or not ref_words:
                bleu_scores.append(0.0)
                continue
            
            # 计算1-gram和2-gram重叠
            gen_1gram = set(gen_words)
            ref_1gram = set(ref_words)
            
            gen_2gram = set(tuple(gen_words[i:i+2]) for i in range(len(gen_words)-1))
            ref_2gram = set(tuple(ref_words[i:i+2]) for i in range(len(ref_words)-1))
            
            # 简化的BLEU计算
            precision_1 = len(gen_1gram & ref_1gram) / len(gen_1gram) if gen_1gram else 0
            precision_2 = len(gen_2gram & ref_2gram) / len(gen_2gram) if gen_2gram else 0
            
            # 长度惩罚
            bp = min(1.0, len(gen_words) / len(ref_words)) if ref_words else 0
            
            # 简化的BLEU分数
            bleu = bp * (precision_1 * precision_2) ** 0.5
            bleu_scores.append(bleu)
        
        return bleu_scores
    
    def comprehensive_evaluation(self, 
                               test_data: Dict[str, List[Any]],
                               save_results: bool = True,
                               results_file: str = "evaluation_results.json") -> Dict[str, Any]:
        """
        综合评估
        
        Args:
            test_data: 测试数据字典
            save_results: 是否保存结果
            results_file: 结果文件名
            
        Returns:
            综合评估结果
        """
        print("开始综合评估...")
        
        results = {}
        
        # 困惑度评估
        if "texts" in test_data:
            results["perplexity"] = self.evaluate_perplexity(test_data["texts"])
        
        # 生成质量评估
        if "prompts" in test_data:
            results["generation_quality"] = self.evaluate_generation_quality(
                test_data["prompts"]
            )
        
        # 分类任务评估
        if "classification" in test_data:
            results["classification"] = self.evaluate_classification(
                test_data["classification"]
            )
        
        # 问答任务评估
        if "qa" in test_data:
            results["qa"] = self.evaluate_qa_task(test_data["qa"])
        
        # 保存结果
        if save_results:
            with open(results_file, 'w', encoding='utf-8') as f:
                # 转换numpy类型为Python类型以便JSON序列化
                json_results = self._convert_numpy_types(results)
                json.dump(json_results, f, ensure_ascii=False, indent=2)
            print(f"评估结果已保存到: {results_file}")
        
        return results
    
    def _convert_numpy_types(self, obj):
        """转换numpy类型为Python类型"""
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, dict):
            return {key: self._convert_numpy_types(value) for key, value in obj.items()}
        elif isinstance(obj, list):
            return [self._convert_numpy_types(item) for item in obj]
        else:
            return obj
    
    def plot_evaluation_results(self, 
                               results: Dict[str, Any],
                               save_path: Optional[str] = None) -> None:
        """
        绘制评估结果图表
        
        Args:
            results: 评估结果
            save_path: 保存路径
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # 困惑度分布
        if "perplexity" in results and "perplexities" in results["perplexity"]:
            perplexities = results["perplexity"]["perplexities"]
            axes[0, 0].hist(perplexities, bins=20, alpha=0.7)
            axes[0, 0].set_title("困惑度分布")
            axes[0, 0].set_xlabel("困惑度")
            axes[0, 0].set_ylabel("频次")
        
        # 生成长度分布
        if "generation_quality" in results:
            quality = results["generation_quality"]
            if "generated_texts" in quality:
                lengths = [len(text.split()) for text in quality["generated_texts"]]
                axes[0, 1].hist(lengths, bins=20, alpha=0.7, color='orange')
                axes[0, 1].set_title("生成长度分布")
                axes[0, 1].set_xlabel("长度（词数）")
                axes[0, 1].set_ylabel("频次")
        
        # 分类准确率
        if "classification" in results:
            class_results = results["classification"]
            metrics = ["accuracy", "precision", "recall", "f1_score"]
            values = [class_results.get(metric, 0) for metric in metrics]
            axes[1, 0].bar(metrics, values, alpha=0.7, color='green')
            axes[1, 0].set_title("分类性能指标")
            axes[1, 0].set_ylabel("分数")
            axes[1, 0].tick_params(axis='x', rotation=45)
        
        # BLEU分数分布
        if "qa" in results and "bleu_scores" in results["qa"]:
            bleu_scores = results["qa"]["bleu_scores"]
            axes[1, 1].hist(bleu_scores, bins=20, alpha=0.7, color='red')
            axes[1, 1].set_title("BLEU分数分布")
            axes[1, 1].set_xlabel("BLEU分数")
            axes[1, 1].set_ylabel("频次")
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path)
            print(f"评估结果图表已保存到: {save_path}")
        else:
            plt.show()
    
    def benchmark_performance(self, 
                             test_prompts: List[str],
                             num_runs: int = 5) -> Dict[str, Any]:
        """
        性能基准测试
        
        Args:
            test_prompts: 测试提示列表
            num_runs: 运行次数
            
        Returns:
            性能基准结果
        """
        print(f"进行性能基准测试（{num_runs}次运行）...")
        
        all_times = []
        all_tokens_per_second = []
        
        for run in range(num_runs):
            run_times = []
            total_tokens = 0
            
            for prompt in test_prompts:
                start_time = time.time()
                
                # 生成文本
                inputs = self.tokenizer.encode(prompt, return_tensors="pt").to(self.device)
                
                with torch.no_grad():
                    outputs = self.model.generate(
                        inputs,
                        max_length=100,
                        do_sample=True,
                        pad_token_id=self.tokenizer.eos_token_id
                    )
                
                generation_time = time.time() - start_time
                run_times.append(generation_time)
                
                # 计算生成的token数量
                generated_tokens = outputs[0][inputs.shape[1]:]
                total_tokens += len(generated_tokens)
            
            avg_time = np.mean(run_times)
            tokens_per_second = total_tokens / sum(run_times)
            
            all_times.append(avg_time)
            all_tokens_per_second.append(tokens_per_second)
        
        return {
            "avg_generation_time": np.mean(all_times),
            "std_generation_time": np.std(all_times),
            "avg_tokens_per_second": np.mean(all_tokens_per_second),
            "std_tokens_per_second": np.std(all_tokens_per_second),
            "min_generation_time": np.min(all_times),
            "max_generation_time": np.max(all_times)
        }
