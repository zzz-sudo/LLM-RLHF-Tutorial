"""
数据集管理器

作者：五更琉璃
日期：2025年9月7日

负责数据集的下载、存储和管理
"""

import os
import requests
from datasets import load_dataset, get_dataset_infos
from pathlib import Path
from typing import Optional, Dict, Any, List
import json
from tqdm import tqdm


class DatasetManager:
    """数据集管理器"""
    
    def __init__(self, data_dir: str = "data"):
        """
        初始化数据集管理器
        
        Args:
            data_dir: 数据存储根目录
        """
        self.data_dir = Path(data_dir)
        self.raw_dir = self.data_dir / "raw"
        self.processed_dir = self.data_dir / "processed"
        self.custom_dir = self.data_dir / "custom"
        
        # 创建目录
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.custom_dir.mkdir(parents=True, exist_ok=True)
    
    def download_huggingface_dataset(self, 
                                   dataset_name: str, 
                                   subset: Optional[str] = None, 
                                   split: str = "train",
                                   streaming: bool = False) -> Optional[Any]:
        """
        从Hugging Face下载数据集
        
        Args:
            dataset_name: 数据集名称
            subset: 数据集子集名称
            split: 数据分割（train/validation/test）
            streaming: 是否使用流式加载
            
        Returns:
            下载的数据集对象
        """
        try:
            print(f"正在下载数据集: {dataset_name}")
            if subset:
                print(f"子集: {subset}")
            print(f"分割: {split}")
            
            # 加载数据集
            if subset:
                dataset = load_dataset(dataset_name, subset, split=split, streaming=streaming)
            else:
                dataset = load_dataset(dataset_name, split=split, streaming=streaming)
            
            # 保存到本地
            save_path = self.raw_dir / f"{dataset_name.replace('/', '_')}"
            if subset:
                save_path = save_path / subset
            
            save_path.mkdir(parents=True, exist_ok=True)
            
            if not streaming:
                dataset.save_to_disk(str(save_path))
                print(f"数据集已保存到: {save_path}")
                print(f"数据集大小: {len(dataset)} 条记录")
            else:
                # 流式数据集需要特殊处理
                print(f"流式数据集，将逐步保存到: {save_path}")
            
            return dataset
            
        except Exception as e:
            print(f"下载数据集失败: {e}")
            return None
    
    def download_custom_dataset(self, url: str, filename: str) -> Optional[Path]:
        """
        下载自定义数据集
        
        Args:
            url: 下载链接
            filename: 保存的文件名
            
        Returns:
            保存的文件路径
        """
        try:
            print(f"正在下载: {filename}")
            
            response = requests.get(url, stream=True)
            response.raise_for_status()
            
            file_path = self.raw_dir / filename
            
            # 获取文件大小用于进度条
            total_size = int(response.headers.get('content-length', 0))
            
            with open(file_path, 'wb') as f:
                with tqdm(total=total_size, unit='B', unit_scale=True, desc=filename) as pbar:
                    for chunk in response.iter_content(chunk_size=8192):
                        if chunk:
                            f.write(chunk)
                            pbar.update(len(chunk))
            
            print(f"文件已保存到: {file_path}")
            return file_path
            
        except Exception as e:
            print(f"下载失败: {e}")
            return None
    
    def list_available_datasets(self) -> None:
        """列出可用的数据集"""
        print("=== 可用的公开数据集 ===")
        
        datasets_info = {
            "中文数据集": [
                "clue",  # CLUE基准测试
                "ceval",  # C-Eval
                "cmmlu",  # CMMLU
                "Chinese-CLIP/datasets/COCO-CN",  # 中文图像描述
            ],
            "英文数据集": [
                "wikitext",  # 维基百科文本
                "bookcorpus",  # 书籍语料
                "openwebtext",  # 网页文本
                "squad",  # 问答数据集
            ],
            "指令数据集": [
                "tatsu-lab/alpaca",  # Alpaca指令数据
                "databricks/databricks-dolly-15k",  # Dolly数据
                "anon8231489123/ShareGPT_Vicuna_unfiltered",  # ShareGPT
                "mosaicml/dolly_hhrlhf",  # Dolly-HHRLHF
            ],
            "代码数据集": [
                "bigcode/the-stack",  # 代码数据集
                "codeparrot/github-code",  # GitHub代码
                "bigcode/python",  # Python代码
            ]
        }
        
        for category, datasets in datasets_info.items():
            print(f"\n{category}:")
            for dataset in datasets:
                print(f"  - {dataset}")
    
    def get_dataset_info(self, dataset_name: str) -> None:
        """
        获取数据集信息
        
        Args:
            dataset_name: 数据集名称
        """
        try:
            info = get_dataset_infos(dataset_name)
            print(f"=== {dataset_name} 数据集信息 ===")
            for split_name, split_info in info.items():
                print(f"分割: {split_name}")
                print(f"  记录数: {split_info.num_examples}")
                print(f"  特征: {split_info.features}")
                print(f"  下载大小: {split_info.download_size}")
                print(f"  数据集大小: {split_info.dataset_size}")
                print()
        except Exception as e:
            print(f"获取数据集信息失败: {e}")
    
    def load_local_dataset(self, dataset_name: str, subset: Optional[str] = None) -> Optional[Any]:
        """
        加载本地已下载的数据集
        
        Args:
            dataset_name: 数据集名称
            subset: 子集名称
            
        Returns:
            数据集对象
        """
        try:
            load_path = self.raw_dir / f"{dataset_name.replace('/', '_')}"
            if subset:
                load_path = load_path / subset
            
            if not load_path.exists():
                print(f"本地数据集不存在: {load_path}")
                return None
            
            from datasets import load_from_disk
            dataset = load_from_disk(str(load_path))
            print(f"成功加载本地数据集: {dataset_name}")
            print(f"数据集大小: {len(dataset)} 条记录")
            
            return dataset
            
        except Exception as e:
            print(f"加载本地数据集失败: {e}")
            return None
    
    def save_processed_dataset(self, dataset: Any, filename: str, format: str = "jsonl") -> Path:
        """
        保存处理后的数据集
        
        Args:
            dataset: 数据集对象
            filename: 文件名
            format: 保存格式 (jsonl/csv/txt)
            
        Returns:
            保存的文件路径
        """
        output_path = self.processed_dir / filename
        
        if format == "jsonl":
            with open(output_path, 'w', encoding='utf-8') as f:
                for item in dataset:
                    f.write(json.dumps(item, ensure_ascii=False) + '\n')
        elif format == "csv":
            import pandas as pd
            df = pd.DataFrame(dataset)
            df.to_csv(output_path, index=False, encoding='utf-8')
        elif format == "txt":
            with open(output_path, 'w', encoding='utf-8') as f:
                for item in dataset:
                    if isinstance(item, dict):
                        text = item.get('text', str(item))
                    else:
                        text = str(item)
                    f.write(text + '\n')
        
        print(f"处理后的数据集已保存到: {output_path}")
        return output_path
    
    def create_dataset_split(self, dataset: Any, train_ratio: float = 0.8, 
                           val_ratio: float = 0.1, test_ratio: float = 0.1) -> Dict[str, Any]:
        """
        创建训练/验证/测试集分割
        
        Args:
            dataset: 原始数据集
            train_ratio: 训练集比例
            val_ratio: 验证集比例
            test_ratio: 测试集比例
            
        Returns:
            包含三个分割的字典
        """
        from sklearn.model_selection import train_test_split
        
        # 转换为列表以便分割
        data_list = list(dataset)
        
        # 首先分离出训练集
        train_data, temp_data = train_test_split(
            data_list, 
            test_size=(val_ratio + test_ratio), 
            random_state=42
        )
        
        # 然后分离验证集和测试集
        val_data, test_data = train_test_split(
            temp_data,
            test_size=test_ratio / (val_ratio + test_ratio),
            random_state=42
        )
        
        splits = {
            'train': train_data,
            'validation': val_data,
            'test': test_data
        }
        
        print(f"数据集分割完成:")
        print(f"  训练集: {len(train_data)} 条 ({len(train_data)/len(data_list)*100:.1f}%)")
        print(f"  验证集: {len(val_data)} 条 ({len(val_data)/len(data_list)*100:.1f}%)")
        print(f"  测试集: {len(test_data)} 条 ({len(test_data)/len(data_list)*100:.1f}%)")
        
        return splits
