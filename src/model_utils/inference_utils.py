"""
推理工具

作者：五更琉璃
日期：2025年9月7日

提供模型推理和生成功能
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from typing import List, Dict, Any, Optional, Union
import numpy as np
from tqdm import tqdm


class InferenceUtils:
    """推理工具类"""
    
    def __init__(self, model: AutoModelForCausalLM, tokenizer: AutoTokenizer):
        """
        初始化推理工具
        
        Args:
            model: 预训练模型
            tokenizer: 分词器
        """
        self.model = model
        self.tokenizer = tokenizer
        self.device = next(model.parameters()).device
        
        # 设置模型为评估模式
        self.model.eval()
    
    def generate_text(self, 
                     prompt: str,
                     max_length: int = 100,
                     temperature: float = 0.7,
                     top_p: float = 0.9,
                     top_k: int = 50,
                     repetition_penalty: float = 1.1,
                     do_sample: bool = True,
                     num_return_sequences: int = 1) -> List[str]:
        """
        生成文本
        
        Args:
            prompt: 输入提示
            max_length: 最大生成长度
            temperature: 温度参数
            top_p: 核采样参数
            top_k: Top-K采样参数
            repetition_penalty: 重复惩罚
            do_sample: 是否采样
            num_return_sequences: 返回序列数量
            
        Returns:
            生成的文本列表
        """
        # 编码输入
        inputs = self.tokenizer.encode(prompt, return_tensors="pt").to(self.device)
        
        # 生成参数
        generation_config = {
            "max_length": max_length,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "repetition_penalty": repetition_penalty,
            "do_sample": do_sample,
            "num_return_sequences": num_return_sequences,
            "pad_token_id": self.tokenizer.eos_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }
        
        # 生成文本
        with torch.no_grad():
            outputs = self.model.generate(
                inputs,
                **generation_config
            )
        
        # 解码输出
        generated_texts = []
        for output in outputs:
            # 移除输入部分，只保留生成的部分
            generated_tokens = output[inputs.shape[1]:]
            generated_text = self.tokenizer.decode(generated_tokens, skip_special_tokens=True)
            generated_texts.append(generated_text)
        
        return generated_texts
    
    def chat_generation(self, 
                       messages: List[Dict[str, str]],
                       max_length: int = 512,
                       temperature: float = 0.7,
                       system_prompt: str = "") -> str:
        """
        对话生成
        
        Args:
            messages: 对话历史 [{"role": "user", "content": "..."}]
            max_length: 最大长度
            temperature: 温度参数
            system_prompt: 系统提示
            
        Returns:
            生成的回复
        """
        # 构建完整提示
        prompt = system_prompt
        
        for message in messages:
            role = message["role"]
            content = message["content"]
            
            if role == "user":
                prompt += f"用户: {content}\\n"
            elif role == "assistant":
                prompt += f"助手: {content}\\n"
        
        prompt += "助手: "
        
        # 生成回复
        generated_texts = self.generate_text(
            prompt=prompt,
            max_length=max_length,
            temperature=temperature,
            do_sample=True
        )
        
        return generated_texts[0] if generated_texts else ""
    
    def batch_generate(self, 
                      prompts: List[str],
                      max_length: int = 100,
                      temperature: float = 0.7,
                      batch_size: int = 4) -> List[str]:
        """
        批量生成文本
        
        Args:
            prompts: 提示列表
            max_length: 最大长度
            temperature: 温度参数
            batch_size: 批次大小
            
        Returns:
            生成的文本列表
        """
        results = []
        
        for i in tqdm(range(0, len(prompts), batch_size), desc="批量生成"):
            batch_prompts = prompts[i:i + batch_size]
            
            # 编码批次
            batch_inputs = self.tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True
            ).to(self.device)
            
            # 生成
            with torch.no_grad():
                outputs = self.model.generate(
                    batch_inputs["input_ids"],
                    attention_mask=batch_inputs["attention_mask"],
                    max_length=max_length,
                    temperature=temperature,
                    do_sample=True,
                    pad_token_id=self.tokenizer.eos_token_id
                )
            
            # 解码
            for j, output in enumerate(outputs):
                # 移除输入部分
                generated_tokens = output[batch_inputs["input_ids"][j].shape[0]:]
                generated_text = self.tokenizer.decode(generated_tokens, skip_special_tokens=True)
                results.append(generated_text)
        
        return results
    
    def calculate_perplexity(self, texts: List[str]) -> float:
        """
        计算困惑度
        
        Args:
            texts: 文本列表
            
        Returns:
            平均困惑度
        """
        total_loss = 0
        total_tokens = 0
        
        for text in texts:
            # 编码文本
            inputs = self.tokenizer(text, return_tensors="pt").to(self.device)
            
            # 计算损失
            with torch.no_grad():
                outputs = self.model(**inputs, labels=inputs["input_ids"])
                loss = outputs.loss
                total_loss += loss.item() * inputs["input_ids"].numel()
                total_tokens += inputs["input_ids"].numel()
        
        # 计算平均困惑度
        avg_loss = total_loss / total_tokens
        perplexity = np.exp(avg_loss)
        
        return perplexity
    
    def get_attention_weights(self, text: str, layer_idx: int = -1) -> np.ndarray:
        """
        获取注意力权重
        
        Args:
            text: 输入文本
            layer_idx: 层索引（-1表示最后一层）
            
        Returns:
            注意力权重矩阵
        """
        # 编码输入
        inputs = self.tokenizer(text, return_tensors="pt").to(self.device)
        
        # 获取注意力权重
        with torch.no_grad():
            outputs = self.model(**inputs, output_attentions=True)
            attention = outputs.attentions[layer_idx]
        
        # 平均所有注意力头
        attention = attention.mean(dim=1).squeeze(0).cpu().numpy()
        
        return attention
    
    def analyze_generation_quality(self, 
                                  prompt: str,
                                  num_samples: int = 10) -> Dict[str, Any]:
        """
        分析生成质量
        
        Args:
            prompt: 输入提示
            num_samples: 生成样本数
            
        Returns:
            质量分析结果
        """
        # 生成多个样本
        generated_texts = self.generate_text(
            prompt=prompt,
            num_return_sequences=num_samples,
            temperature=0.7,
            do_sample=True
        )
        
        # 计算长度统计
        lengths = [len(text) for text in generated_texts]
        
        # 计算困惑度
        perplexities = []
        for text in generated_texts:
            full_text = prompt + text
            ppl = self.calculate_perplexity([full_text])
            perplexities.append(ppl)
        
        # 计算重复率
        def calculate_repetition(text):
            words = text.split()
            if len(words) < 2:
                return 0
            
            # 计算2-gram重复率
            bigrams = [tuple(words[i:i+2]) for i in range(len(words)-1)]
            unique_bigrams = set(bigrams)
            repetition_rate = 1 - len(unique_bigrams) / len(bigrams) if bigrams else 0
            
            return repetition_rate
        
        repetition_rates = [calculate_repetition(text) for text in generated_texts]
        
        # 分析结果
        analysis = {
            "num_samples": num_samples,
            "avg_length": np.mean(lengths),
            "std_length": np.std(lengths),
            "avg_perplexity": np.mean(perplexities),
            "std_perplexity": np.std(perplexities),
            "avg_repetition": np.mean(repetition_rates),
            "std_repetition": np.std(repetition_rates),
            "generated_texts": generated_texts
        }
        
        return analysis
    
    def interactive_chat(self, system_prompt: str = "你是一个有用的AI助手。"):
        """
        交互式对话
        
        Args:
            system_prompt: 系统提示
        """
        print("开始交互式对话（输入'quit'退出）")
        print("=" * 50)
        
        messages = []
        
        while True:
            user_input = input("\\n用户: ").strip()
            
            if user_input.lower() in ['quit', 'exit', '退出']:
                print("再见！")
                break
            
            if not user_input:
                continue
            
            # 添加用户消息
            messages.append({"role": "user", "content": user_input})
            
            # 生成回复
            try:
                response = self.chat_generation(
                    messages=messages,
                    max_length=512,
                    temperature=0.7,
                    system_prompt=system_prompt
                )
                
                print(f"助手: {response}")
                
                # 添加助手回复
                messages.append({"role": "assistant", "content": response})
                
            except Exception as e:
                print(f"生成回复时出错: {e}")
    
    def save_generation_results(self, 
                               results: List[Dict[str, Any]], 
                               filepath: str):
        """
        保存生成结果
        
        Args:
            results: 生成结果列表
            filepath: 保存路径
        """
        import json
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        
        print(f"生成结果已保存到: {filepath}")
