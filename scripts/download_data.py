#!/usr/bin/env python3
"""
数据下载脚本

作者：五更琉璃
日期：2025年9月7日

用于下载各种公开数据集
"""

import sys
import os
from pathlib import Path

# 添加项目根目录到Python路径
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from src.data_processing import DatasetManager
import argparse


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="下载数据集")
    parser.add_argument("--dataset", type=str, required=True, help="数据集名称")
    parser.add_argument("--subset", type=str, help="数据集子集")
    parser.add_argument("--split", type=str, default="train", help="数据分割")
    parser.add_argument("--data_dir", type=str, default="data", help="数据存储目录")
    parser.add_argument("--force", action="store_true", help="强制重新下载")
    
    args = parser.parse_args()
    
    # 创建数据集管理器
    dataset_manager = DatasetManager(args.data_dir)
    
    # 列出可用数据集
    if args.dataset == "list":
        dataset_manager.list_available_datasets()
        return
    
    # 获取数据集信息
    if args.dataset == "info":
        dataset_name = input("请输入数据集名称: ")
        dataset_manager.get_dataset_info(dataset_name)
        return
    
    # 下载数据集
    print(f"正在下载数据集: {args.dataset}")
    if args.subset:
        print(f"子集: {args.subset}")
    print(f"分割: {args.split}")
    
    dataset = dataset_manager.download_huggingface_dataset(
        dataset_name=args.dataset,
        subset=args.subset,
        split=args.split
    )
    
    if dataset is not None:
        print("数据集下载成功！")
        print(f"数据集大小: {len(dataset)} 条记录")
        
        # 显示前几条数据
        print("\\n前3条数据预览:")
        for i in range(min(3, len(dataset))):
            print(f"{i+1}. {dataset[i]}")
    else:
        print("数据集下载失败！")


if __name__ == "__main__":
    main()
