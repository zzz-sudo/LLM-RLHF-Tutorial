"""
模型加载器

作者：五更琉璃
日期：2025年9月7日

负责预训练模型的下载、加载和配置
"""

import torch
from transformers import (
    AutoTokenizer, 
    AutoModelForCausalLM, 
    AutoConfig,
    BitsAndBytesConfig
)
from pathlib import Path
from typing import Optional, Dict, Any, Union
import os
from huggingface_hub import snapshot_download


class ModelLoader:
    """模型加载器"""
    
    def __init__(self, model_dir: str = "models/pretrained"):
        """
        初始化模型加载器
        
        Args:
            model_dir: 模型存储目录
        """
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        
        # 支持的模型列表
        self.supported_models = {
            "chinese": {
                "chatglm2-6b": "THUDM/chatglm2-6b",
                "baichuan-7b": "baichuan-inc/Baichuan-7B",
                "qwen-7b": "Qwen/Qwen-7B",
                "internlm-7b": "internlm/internlm-7b"
            },
            "english": {
                "llama2-7b": "meta-llama/Llama-2-7b-hf",
                "llama2-13b": "meta-llama/Llama-2-13b-hf", 
                "mistral-7b": "mistralai/Mistral-7B-v0.1",
                "falcon-7b": "tiiuae/falcon-7b"
            },
            "multilingual": {
                "bloom-7b": "bigscience/bloom-7b1",
                "xglm-7b": "facebook/xglm-7.5B",
                "mpt-7b": "mosaicml/mpt-7b"
            }
        }
    
    def list_available_models(self) -> None:
        """列出可用的模型"""
        print("=== 可用的预训练模型 ===")
        
        for category, models in self.supported_models.items():
            print(f"\\n{category.upper()}:")
            for model_name, model_path in models.items():
                print(f"  - {model_name}: {model_path}")
    
    def download_model(self, model_name: str, model_path: str, 
                      force_download: bool = False) -> Optional[Path]:
        """
        下载模型到本地
        
        Args:
            model_name: 模型名称
            model_path: Hugging Face模型路径
            force_download: 是否强制重新下载
            
        Returns:
            本地模型路径
        """
        local_path = self.model_dir / model_name
        
        if local_path.exists() and not force_download:
            print(f"模型已存在: {local_path}")
            return local_path
        
        try:
            print(f"正在下载模型: {model_name}")
            print(f"模型路径: {model_path}")
            
            # 使用snapshot_download下载整个模型仓库
            downloaded_path = snapshot_download(
                repo_id=model_path,
                local_dir=str(local_path),
                local_dir_use_symlinks=False
            )
            
            print(f"模型下载完成: {downloaded_path}")
            return Path(downloaded_path)
            
        except Exception as e:
            print(f"下载模型失败: {e}")
            return None
    
    def load_tokenizer(self, model_path: Union[str, Path], 
                      model_name: Optional[str] = None) -> Optional[AutoTokenizer]:
        """
        加载分词器
        
        Args:
            model_path: 模型路径
            model_name: 模型名称（用于特殊处理）
            
        Returns:
            分词器对象
        """
        try:
            print(f"正在加载分词器: {model_path}")
            
            # 特殊模型的分词器配置
            tokenizer_kwargs = {}
            
            if model_name and "chatglm" in model_name.lower():
                # ChatGLM需要特殊配置
                tokenizer_kwargs["trust_remote_code"] = True
            elif model_name and "qwen" in model_name.lower():
                # Qwen需要特殊配置
                tokenizer_kwargs["trust_remote_code"] = True
            
            tokenizer = AutoTokenizer.from_pretrained(
                str(model_path),
                **tokenizer_kwargs
            )
            
            # 设置pad_token
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            
            print("分词器加载成功")
            return tokenizer
            
        except Exception as e:
            print(f"加载分词器失败: {e}")
            return None
    
    def load_model(self, model_path: Union[str, Path], 
                  model_name: Optional[str] = None,
                  device_map: str = "auto",
                  torch_dtype: torch.dtype = torch.float16,
                  load_in_8bit: bool = False,
                  load_in_4bit: bool = False) -> Optional[AutoModelForCausalLM]:
        """
        加载模型
        
        Args:
            model_path: 模型路径
            model_name: 模型名称
            device_map: 设备映射
            torch_dtype: 数据类型
            load_in_8bit: 是否使用8位量化
            load_in_4bit: 是否使用4位量化
            
        Returns:
            模型对象
        """
        try:
            print(f"正在加载模型: {model_path}")
            
            # 量化配置
            quantization_config = None
            if load_in_4bit:
                quantization_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch_dtype,
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4"
                )
            elif load_in_8bit:
                quantization_config = BitsAndBytesConfig(load_in_8bit=True)
            
            # 模型加载参数
            model_kwargs = {
                "device_map": device_map,
                "torch_dtype": torch_dtype,
                "trust_remote_code": True if model_name and any(x in model_name.lower() for x in ["chatglm", "qwen", "baichuan"]) else False
            }
            
            if quantization_config:
                model_kwargs["quantization_config"] = quantization_config
            
            # 加载模型
            model = AutoModelForCausalLM.from_pretrained(
                str(model_path),
                **model_kwargs
            )
            
            print("模型加载成功")
            print(f"模型参数量: {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B")
            
            return model
            
        except Exception as e:
            print(f"加载模型失败: {e}")
            return None
    
    def load_model_and_tokenizer(self, model_name: str, 
                               model_path: Optional[str] = None,
                               **kwargs) -> tuple[Optional[AutoModelForCausalLM], Optional[AutoTokenizer]]:
        """
        同时加载模型和分词器
        
        Args:
            model_name: 模型名称
            model_path: 模型路径（如果为None则从预设列表查找）
            **kwargs: 其他参数
            
        Returns:
            (模型, 分词器) 元组
        """
        # 查找模型路径
        if model_path is None:
            model_path = None
            for category, models in self.supported_models.items():
                if model_name in models:
                    model_path = models[model_name]
                    break
            
            if model_path is None:
                print(f"未找到模型: {model_name}")
                return None, None
        
        # 下载模型（如果需要）
        local_path = self.download_model(model_name, model_path)
        if local_path is None:
            return None, None
        
        # 加载分词器
        tokenizer = self.load_tokenizer(local_path, model_name)
        if tokenizer is None:
            return None, None
        
        # 加载模型
        model = self.load_model(local_path, model_name, **kwargs)
        if model is None:
            return None, None
        
        return model, tokenizer
    
    def get_model_info(self, model: AutoModelForCausalLM) -> Dict[str, Any]:
        """
        获取模型信息
        
        Args:
            model: 模型对象
            
        Returns:
            模型信息字典
        """
        info = {
            "model_type": model.config.model_type,
            "vocab_size": model.config.vocab_size,
            "hidden_size": model.config.hidden_size,
            "num_layers": model.config.num_hidden_layers,
            "num_attention_heads": model.config.num_attention_heads,
            "max_position_embeddings": getattr(model.config, 'max_position_embeddings', 'N/A'),
            "total_parameters": sum(p.numel() for p in model.parameters()),
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad)
        }
        
        return info
    
    def print_model_info(self, model: AutoModelForCausalLM) -> None:
        """
        打印模型信息
        
        Args:
            model: 模型对象
        """
        info = self.get_model_info(model)
        
        print("=== 模型信息 ===")
        print(f"模型类型: {info['model_type']}")
        print(f"词汇表大小: {info['vocab_size']:,}")
        print(f"隐藏层维度: {info['hidden_size']}")
        print(f"层数: {info['num_layers']}")
        print(f"注意力头数: {info['num_attention_heads']}")
        print(f"最大位置编码: {info['max_position_embeddings']}")
        print(f"总参数量: {info['total_parameters']:,} ({info['total_parameters']/1e9:.2f}B)")
        print(f"可训练参数量: {info['trainable_parameters']:,}")
    
    def save_model(self, model: AutoModelForCausalLM, tokenizer: AutoTokenizer, 
                  save_path: Union[str, Path]) -> bool:
        """
        保存模型和分词器
        
        Args:
            model: 模型对象
            tokenizer: 分词器对象
            save_path: 保存路径
            
        Returns:
            是否保存成功
        """
        try:
            save_path = Path(save_path)
            save_path.mkdir(parents=True, exist_ok=True)
            
            print(f"正在保存模型到: {save_path}")
            
            # 保存模型
            model.save_pretrained(str(save_path))
            
            # 保存分词器
            tokenizer.save_pretrained(str(save_path))
            
            print("模型保存成功")
            return True
            
        except Exception as e:
            print(f"保存模型失败: {e}")
            return False
