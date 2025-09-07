"""
文本清洗工具

作者：五更琉璃
日期：2025年9月7日

提供各种文本清洗和预处理功能
"""

import re
import html
import unicodedata
from typing import List, Dict, Any, Optional
import jieba
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import spacy


class TextCleaner:
    """文本清洗器"""
    
    def __init__(self, language: str = "zh"):
        """
        初始化文本清洗器
        
        Args:
            language: 语言类型 (zh/en)
        """
        self.language = language
        
        # 下载必要的NLTK数据
        try:
            nltk.download('punkt', quiet=True)
            nltk.download('stopwords', quiet=True)
        except:
            pass
        
        # 加载spaCy模型（如果可用）
        self.nlp = None
        if language == "en":
            try:
                self.nlp = spacy.load("en_core_web_sm")
            except OSError:
                print("警告: 未找到spaCy英文模型，某些功能可能不可用")
    
    def clean_html(self, text: str) -> str:
        """
        移除HTML标签
        
        Args:
            text: 原始文本
            
        Returns:
            清洗后的文本
        """
        # 移除HTML标签
        text = re.sub(r'<[^>]+>', '', text)
        
        # 解码HTML实体
        text = html.unescape(text)
        
        return text
    
    def clean_special_chars(self, text: str) -> str:
        """
        清理特殊字符
        
        Args:
            text: 原始文本
            
        Returns:
            清洗后的文本
        """
        # 移除控制字符
        text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]', '', text)
        
        # 移除多余的空白字符
        text = re.sub(r'\s+', ' ', text)
        
        # 移除首尾空白
        text = text.strip()
        
        return text
    
    def normalize_unicode(self, text: str) -> str:
        """
        标准化Unicode字符
        
        Args:
            text: 原始文本
            
        Returns:
            标准化后的文本
        """
        # 标准化Unicode
        text = unicodedata.normalize('NFKC', text)
        
        return text
    
    def remove_urls(self, text: str) -> str:
        """
        移除URL链接
        
        Args:
            text: 原始文本
            
        Returns:
            清洗后的文本
        """
        # 移除HTTP/HTTPS链接
        text = re.sub(r'https?://\S+', '', text)
        
        # 移除www链接
        text = re.sub(r'www\.\S+', '', text)
        
        return text
    
    def remove_emails(self, text: str) -> str:
        """
        移除邮箱地址
        
        Args:
            text: 原始文本
            
        Returns:
            清洗后的文本
        """
        text = re.sub(r'\S+@\S+', '', text)
        return text
    
    def remove_phone_numbers(self, text: str) -> str:
        """
        移除电话号码
        
        Args:
            text: 原始文本
            
        Returns:
            清洗后的文本
        """
        # 中文手机号
        text = re.sub(r'1[3-9]\d{9}', '', text)
        
        # 国际电话号码
        text = re.sub(r'\+?[\d\s\-\(\)]{10,}', '', text)
        
        return text
    
    def clean_punctuation(self, text: str, keep_basic: bool = True) -> str:
        """
        清理标点符号
        
        Args:
            text: 原始文本
            keep_basic: 是否保留基本标点
            
        Returns:
            清洗后的文本
        """
        if keep_basic:
            # 保留基本标点符号
            text = re.sub(r'[^\w\s\u4e00-\u9fff.,!?;:()\[\]{}"\'\-]', '', text)
        else:
            # 移除所有标点符号
            text = re.sub(r'[^\w\s\u4e00-\u9fff]', '', text)
        
        return text
    
    def remove_extra_spaces(self, text: str) -> str:
        """
        移除多余空格
        
        Args:
            text: 原始文本
            
        Returns:
            清洗后的文本
        """
        # 移除多余空格
        text = re.sub(r'\s+', ' ', text)
        
        # 移除首尾空格
        text = text.strip()
        
        return text
    
    def clean_text(self, text: str, 
                  remove_html: bool = True,
                  remove_urls: bool = True,
                  remove_emails: bool = True,
                  remove_phones: bool = True,
                  clean_punctuation: bool = True,
                  normalize_unicode: bool = True) -> str:
        """
        综合文本清洗
        
        Args:
            text: 原始文本
            remove_html: 是否移除HTML
            remove_urls: 是否移除URL
            remove_emails: 是否移除邮箱
            remove_phones: 是否移除电话
            clean_punctuation: 是否清理标点
            normalize_unicode: 是否标准化Unicode
            
        Returns:
            清洗后的文本
        """
        if not isinstance(text, str):
            text = str(text)
        
        # 基本清洗
        if normalize_unicode:
            text = self.normalize_unicode(text)
        
        if remove_html:
            text = self.clean_html(text)
        
        if remove_urls:
            text = self.remove_urls(text)
        
        if remove_emails:
            text = self.remove_emails(text)
        
        if remove_phones:
            text = self.remove_phone_numbers(text)
        
        if clean_punctuation:
            text = self.clean_punctuation(text)
        
        # 清理特殊字符和多余空格
        text = self.clean_special_chars(text)
        text = self.remove_extra_spaces(text)
        
        return text
    
    def tokenize_chinese(self, text: str) -> List[str]:
        """
        中文分词
        
        Args:
            text: 中文文本
            
        Returns:
            分词结果列表
        """
        # 使用jieba分词
        tokens = list(jieba.cut(text))
        
        # 过滤空字符串
        tokens = [token for token in tokens if token.strip()]
        
        return tokens
    
    def tokenize_english(self, text: str) -> List[str]:
        """
        英文分词
        
        Args:
            text: 英文文本
            
        Returns:
            分词结果列表
        """
        # 使用NLTK分词
        tokens = word_tokenize(text)
        
        # 转换为小写
        tokens = [token.lower() for token in tokens]
        
        return tokens
    
    def remove_stopwords(self, tokens: List[str]) -> List[str]:
        """
        移除停用词
        
        Args:
            tokens: 分词结果
            
        Returns:
            移除停用词后的分词结果
        """
        if self.language == "en":
            try:
                stop_words = set(stopwords.words('english'))
                tokens = [token for token in tokens if token not in stop_words]
            except:
                pass
        elif self.language == "zh":
            # 中文停用词列表
            chinese_stopwords = {
                '的', '了', '在', '是', '我', '有', '和', '就', '不', '人', '都', '一', '一个', '上', '也', '很', '到', '说', '要', '去', '你', '会', '着', '没有', '看', '好', '自己', '这'
            }
            tokens = [token for token in tokens if token not in chinese_stopwords]
        
        return tokens
    
    def process_text(self, text: str, 
                    tokenize: bool = True,
                    remove_stopwords: bool = True) -> List[str]:
        """
        完整的文本处理流程
        
        Args:
            text: 原始文本
            tokenize: 是否分词
            remove_stopwords: 是否移除停用词
            
        Returns:
            处理后的分词结果
        """
        # 清洗文本
        cleaned_text = self.clean_text(text)
        
        if not tokenize:
            return [cleaned_text]
        
        # 分词
        if self.language == "zh":
            tokens = self.tokenize_chinese(cleaned_text)
        else:
            tokens = self.tokenize_english(cleaned_text)
        
        # 移除停用词
        if remove_stopwords:
            tokens = self.remove_stopwords(tokens)
        
        return tokens
    
    def batch_process(self, texts: List[str], **kwargs) -> List[List[str]]:
        """
        批量处理文本
        
        Args:
            texts: 文本列表
            **kwargs: 其他参数
            
        Returns:
            处理后的分词结果列表
        """
        results = []
        for text in texts:
            result = self.process_text(text, **kwargs)
            results.append(result)
        
        return results
    
    def get_text_statistics(self, texts: List[str]) -> Dict[str, Any]:
        """
        获取文本统计信息
        
        Args:
            texts: 文本列表
            
        Returns:
            统计信息字典
        """
        if not texts:
            return {}
        
        # 基本统计
        total_texts = len(texts)
        total_chars = sum(len(text) for text in texts)
        total_words = sum(len(self.process_text(text, tokenize=True)) for text in texts)
        
        # 长度统计
        char_lengths = [len(text) for text in texts]
        word_lengths = [len(self.process_text(text, tokenize=True)) for text in texts]
        
        stats = {
            'total_texts': total_texts,
            'total_chars': total_chars,
            'total_words': total_words,
            'avg_chars_per_text': total_chars / total_texts if total_texts > 0 else 0,
            'avg_words_per_text': total_words / total_texts if total_texts > 0 else 0,
            'min_chars': min(char_lengths) if char_lengths else 0,
            'max_chars': max(char_lengths) if char_lengths else 0,
            'min_words': min(word_lengths) if word_lengths else 0,
            'max_words': max(word_lengths) if word_lengths else 0,
        }
        
        return stats
