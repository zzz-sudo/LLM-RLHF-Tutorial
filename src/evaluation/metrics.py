"""
评估指标计算

作者：五更琉璃
日期：2025年9月7日

提供各种评估指标的计算功能
"""

import numpy as np
from typing import List, Dict, Any, Optional, Union
import re
from collections import Counter
import math


class MetricsCalculator:
    """评估指标计算器"""
    
    def __init__(self):
        """初始化指标计算器"""
        pass
    
    def calculate_bleu_score(self, 
                           predictions: List[str], 
                           references: List[List[str]],
                           max_n: int = 4) -> Dict[str, float]:
        """
        计算BLEU分数
        
        Args:
            predictions: 预测文本列表
            references: 参考文本列表（每个预测对应多个参考）
            max_n: 最大n-gram长度
            
        Returns:
            BLEU分数字典
        """
        bleu_scores = []
        
        for pred, refs in zip(predictions, references):
            # 计算单个预测的BLEU分数
            bleu = self._calculate_single_bleu(pred, refs, max_n)
            bleu_scores.append(bleu)
        
        return {
            "bleu_1": np.mean([score["bleu_1"] for score in bleu_scores]),
            "bleu_2": np.mean([score["bleu_2"] for score in bleu_scores]),
            "bleu_3": np.mean([score["bleu_3"] for score in bleu_scores]),
            "bleu_4": np.mean([score["bleu_4"] for score in bleu_scores]),
            "bleu_avg": np.mean([score["bleu_avg"] for score in bleu_scores])
        }
    
    def _calculate_single_bleu(self, 
                              prediction: str, 
                              references: List[str], 
                              max_n: int = 4) -> Dict[str, float]:
        """计算单个预测的BLEU分数"""
        pred_tokens = self._tokenize(prediction)
        ref_tokens_list = [self._tokenize(ref) for ref in references]
        
        # 计算各阶n-gram的精确度
        precisions = []
        
        for n in range(1, max_n + 1):
            pred_ngrams = self._get_ngrams(pred_tokens, n)
            ref_ngrams_list = [self._get_ngrams(ref_tokens, n) for ref_tokens in ref_tokens_list]
            
            # 计算精确度
            precision = self._calculate_precision(pred_ngrams, ref_ngrams_list)
            precisions.append(precision)
        
        # 计算长度惩罚
        bp = self._calculate_brevity_penalty(pred_tokens, ref_tokens_list)
        
        # 计算BLEU分数
        bleu_scores = {}
        for i, precision in enumerate(precisions):
            bleu_scores[f"bleu_{i+1}"] = bp * precision
        
        bleu_scores["bleu_avg"] = bp * np.mean(precisions)
        
        return bleu_scores
    
    def _tokenize(self, text: str) -> List[str]:
        """分词"""
        # 简单的分词，实际应用中可能需要更复杂的分词器
        return text.lower().split()
    
    def _get_ngrams(self, tokens: List[str], n: int) -> Counter:
        """获取n-gram"""
        ngrams = []
        for i in range(len(tokens) - n + 1):
            ngram = tuple(tokens[i:i+n])
            ngrams.append(ngram)
        return Counter(ngrams)
    
    def _calculate_precision(self, 
                           pred_ngrams: Counter, 
                           ref_ngrams_list: List[Counter]) -> float:
        """计算精确度"""
        if not pred_ngrams:
            return 0.0
        
        # 计算每个n-gram在参考中的最大出现次数
        max_ref_counts = {}
        for ref_ngrams in ref_ngrams_list:
            for ngram, count in ref_ngrams.items():
                max_ref_counts[ngram] = max(max_ref_counts.get(ngram, 0), count)
        
        # 计算匹配的n-gram数量
        matches = 0
        for ngram, count in pred_ngrams.items():
            matches += min(count, max_ref_counts.get(ngram, 0))
        
        return matches / sum(pred_ngrams.values())
    
    def _calculate_brevity_penalty(self, 
                                  pred_tokens: List[str], 
                                  ref_tokens_list: List[List[str]]) -> float:
        """计算长度惩罚"""
        pred_len = len(pred_tokens)
        ref_lens = [len(ref_tokens) for ref_tokens in ref_tokens_list]
        
        # 找到最接近预测长度的参考长度
        closest_ref_len = min(ref_lens, key=lambda x: abs(x - pred_len))
        
        if pred_len > closest_ref_len:
            return 1.0
        else:
            return math.exp(1 - closest_ref_len / pred_len)
    
    def calculate_rouge_score(self, 
                            predictions: List[str], 
                            references: List[str]) -> Dict[str, float]:
        """
        计算ROUGE分数
        
        Args:
            predictions: 预测文本列表
            references: 参考文本列表
            
        Returns:
            ROUGE分数字典
        """
        rouge_1_scores = []
        rouge_2_scores = []
        rouge_l_scores = []
        
        for pred, ref in zip(predictions, references):
            # ROUGE-1
            rouge_1 = self._calculate_rouge_n(pred, ref, 1)
            rouge_1_scores.append(rouge_1)
            
            # ROUGE-2
            rouge_2 = self._calculate_rouge_n(pred, ref, 2)
            rouge_2_scores.append(rouge_2)
            
            # ROUGE-L
            rouge_l = self._calculate_rouge_l(pred, ref)
            rouge_l_scores.append(rouge_l)
        
        return {
            "rouge_1": np.mean(rouge_1_scores),
            "rouge_2": np.mean(rouge_2_scores),
            "rouge_l": np.mean(rouge_l_scores)
        }
    
    def _calculate_rouge_n(self, prediction: str, reference: str, n: int) -> float:
        """计算ROUGE-N分数"""
        pred_ngrams = self._get_ngrams(self._tokenize(prediction), n)
        ref_ngrams = self._get_ngrams(self._tokenize(reference), n)
        
        if not ref_ngrams:
            return 0.0
        
        # 计算重叠的n-gram数量
        overlap = sum(min(pred_ngrams[ngram], ref_ngrams[ngram]) for ngram in pred_ngrams)
        
        return overlap / sum(ref_ngrams.values())
    
    def _calculate_rouge_l(self, prediction: str, reference: str) -> float:
        """计算ROUGE-L分数"""
        pred_tokens = self._tokenize(prediction)
        ref_tokens = self._tokenize(reference)
        
        if not pred_tokens or not ref_tokens:
            return 0.0
        
        # 计算最长公共子序列
        lcs_length = self._longest_common_subsequence(pred_tokens, ref_tokens)
        
        precision = lcs_length / len(pred_tokens)
        recall = lcs_length / len(ref_tokens)
        
        if precision + recall == 0:
            return 0.0
        
        f1 = 2 * precision * recall / (precision + recall)
        return f1
    
    def _longest_common_subsequence(self, seq1: List[str], seq2: List[str]) -> int:
        """计算最长公共子序列长度"""
        m, n = len(seq1), len(seq2)
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if seq1[i-1] == seq2[j-1]:
                    dp[i][j] = dp[i-1][j-1] + 1
                else:
                    dp[i][j] = max(dp[i-1][j], dp[i][j-1])
        
        return dp[m][n]
    
    def calculate_meteor_score(self, 
                             predictions: List[str], 
                             references: List[str]) -> float:
        """
        计算METEOR分数
        
        Args:
            predictions: 预测文本列表
            references: 参考文本列表
            
        Returns:
            METEOR分数
        """
        meteor_scores = []
        
        for pred, ref in zip(predictions, references):
            meteor = self._calculate_single_meteor(pred, ref)
            meteor_scores.append(meteor)
        
        return np.mean(meteor_scores)
    
    def _calculate_single_meteor(self, prediction: str, reference: str) -> float:
        """计算单个METEOR分数"""
        pred_tokens = self._tokenize(prediction)
        ref_tokens = self._tokenize(reference)
        
        if not pred_tokens or not ref_tokens:
            return 0.0
        
        # 计算精确匹配
        pred_set = set(pred_tokens)
        ref_set = set(ref_tokens)
        
        matches = len(pred_set & ref_set)
        
        if matches == 0:
            return 0.0
        
        precision = matches / len(pred_tokens)
        recall = matches / len(ref_tokens)
        
        # 计算调和平均数
        f1 = 2 * precision * recall / (precision + recall)
        
        # 简化的METEOR分数（实际应用中需要更复杂的计算）
        return f1
    
    def calculate_bertscore(self, 
                          predictions: List[str], 
                          references: List[str]) -> Dict[str, float]:
        """
        计算BERTScore
        
        Args:
            predictions: 预测文本列表
            references: 参考文本列表
            
        Returns:
            BERTScore字典
        """
        # 这里使用简化的BERTScore计算
        # 实际应用中应该使用bert_score库
        
        precision_scores = []
        recall_scores = []
        f1_scores = []
        
        for pred, ref in zip(predictions, references):
            # 简化的语义相似度计算
            similarity = self._calculate_semantic_similarity(pred, ref)
            
            # 使用相似度作为精确度和召回率的近似
            precision_scores.append(similarity)
            recall_scores.append(similarity)
            f1_scores.append(similarity)
        
        return {
            "bert_precision": np.mean(precision_scores),
            "bert_recall": np.mean(recall_scores),
            "bert_f1": np.mean(f1_scores)
        }
    
    def _calculate_semantic_similarity(self, text1: str, text2: str) -> float:
        """计算语义相似度（简化版本）"""
        # 使用简单的词汇重叠作为语义相似度的近似
        tokens1 = set(self._tokenize(text1))
        tokens2 = set(self._tokenize(text2))
        
        if not tokens1 or not tokens2:
            return 0.0
        
        intersection = len(tokens1 & tokens2)
        union = len(tokens1 | tokens2)
        
        return intersection / union
    
    def calculate_diversity_metrics(self, texts: List[str]) -> Dict[str, float]:
        """
        计算多样性指标
        
        Args:
            texts: 文本列表
            
        Returns:
            多样性指标字典
        """
        if not texts:
            return {}
        
        # 词汇多样性
        all_tokens = []
        for text in texts:
            tokens = self._tokenize(text)
            all_tokens.extend(tokens)
        
        unique_tokens = set(all_tokens)
        vocabulary_diversity = len(unique_tokens) / len(all_tokens) if all_tokens else 0
        
        # 重复率
        repetition_rates = []
        for text in texts:
            tokens = self._tokenize(text)
            if len(tokens) < 2:
                repetition_rates.append(0.0)
                continue
            
            # 计算2-gram重复率
            bigrams = [tuple(tokens[i:i+2]) for i in range(len(tokens)-1)]
            unique_bigrams = set(bigrams)
            repetition_rate = 1 - len(unique_bigrams) / len(bigrams) if bigrams else 0
            repetition_rates.append(repetition_rate)
        
        avg_repetition_rate = np.mean(repetition_rates)
        
        # 长度多样性
        lengths = [len(self._tokenize(text)) for text in texts]
        length_diversity = np.std(lengths) / np.mean(lengths) if np.mean(lengths) > 0 else 0
        
        return {
            "vocabulary_diversity": vocabulary_diversity,
            "avg_repetition_rate": avg_repetition_rate,
            "length_diversity": length_diversity,
            "unique_tokens": len(unique_tokens),
            "total_tokens": len(all_tokens)
        }
    
    def calculate_coherence_score(self, texts: List[str]) -> float:
        """
        计算连贯性分数
        
        Args:
            texts: 文本列表
            
        Returns:
            连贯性分数
        """
        if not texts:
            return 0.0
        
        coherence_scores = []
        
        for text in texts:
            # 简化的连贯性计算
            # 使用句子间的词汇重叠作为连贯性的度量
            sentences = re.split(r'[.!?]+', text)
            sentences = [s.strip() for s in sentences if s.strip()]
            
            if len(sentences) < 2:
                coherence_scores.append(1.0)
                continue
            
            # 计算相邻句子的词汇重叠
            overlaps = []
            for i in range(len(sentences) - 1):
                sent1_tokens = set(self._tokenize(sentences[i]))
                sent2_tokens = set(self._tokenize(sentences[i + 1]))
                
                if sent1_tokens and sent2_tokens:
                    overlap = len(sent1_tokens & sent2_tokens) / len(sent1_tokens | sent2_tokens)
                    overlaps.append(overlap)
            
            avg_overlap = np.mean(overlaps) if overlaps else 0.0
            coherence_scores.append(avg_overlap)
        
        return np.mean(coherence_scores)
    
    def calculate_comprehensive_metrics(self, 
                                      predictions: List[str],
                                      references: List[str]) -> Dict[str, Any]:
        """
        计算综合指标
        
        Args:
            predictions: 预测文本列表
            references: 参考文本列表
            
        Returns:
            综合指标字典
        """
        metrics = {}
        
        # BLEU分数
        if references:
            refs_list = [[ref] for ref in references]
            metrics["bleu"] = self.calculate_bleu_score(predictions, refs_list)
        
        # ROUGE分数
        if references:
            metrics["rouge"] = self.calculate_rouge_score(predictions, references)
        
        # METEOR分数
        if references:
            metrics["meteor"] = self.calculate_meteor_score(predictions, references)
        
        # BERTScore
        if references:
            metrics["bertscore"] = self.calculate_bertscore(predictions, references)
        
        # 多样性指标
        metrics["diversity"] = self.calculate_diversity_metrics(predictions)
        
        # 连贯性分数
        metrics["coherence"] = self.calculate_coherence_score(predictions)
        
        return metrics
