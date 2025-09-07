#!/usr/bin/env python3
"""
清理所有生成的文件

作者：五更琉璃
日期：2025年9月7日

清理所有生成的数据、模型和临时文件，保留核心代码
"""

import os
import shutil
from pathlib import Path

def cleanup_directories():
    """清理目录"""
    print("正在清理目录...")
    
    # 要清理的目录
    dirs_to_clean = [
        'data/raw',
        'data/processed', 
        'data/custom',
        'models/pretrained',
        'models/finetuned',
        'models/improved',
        'models/rlhf',
        'models/feedback_trained',
        'flagged',
        'wandb',
        'mlruns',
        '__pycache__'
    ]
    
    for dir_path in dirs_to_clean:
        if Path(dir_path).exists():
            try:
                shutil.rmtree(dir_path)
                print(f" 删除目录: {dir_path}")
            except Exception as e:
                print(f" 删除失败 {dir_path}: {e}")

def cleanup_files():
    """清理文件"""
    print("\n正在清理文件...")
    
    # 要清理的文件
    files_to_clean = [
        '*.log',
        '*.csv',
        '*.json',
        '*.jsonl',
        '*.pkl',
        '*.bin',
        '*.safetensors',
        '*.pt',
        '*.pth',
        'feedback_training_summary.json',
        'final_report.json',
        'PROCESS_FLOW.md',
        'main.py',
        'cleanup_files.py',
        'create_timeline.py',
        'cleanup_all.py'
    ]
    
    # 清理当前目录的文件
    for pattern in files_to_clean:
        for file_path in Path('.').glob(pattern):
            try:
                if file_path.is_file():
                    file_path.unlink()
                    print(f" 删除文件: {file_path}")
            except Exception as e:
                print(f" 删除失败 {file_path}: {e}")

def cleanup_src_cache():
    """清理src目录的缓存"""
    print("\n正在清理src目录缓存...")
    
    for root, dirs, files in os.walk('src'):
        # 删除__pycache__目录
        if '__pycache__' in dirs:
            cache_path = Path(root) / '__pycache__'
            try:
                shutil.rmtree(cache_path)
                print(f" 删除缓存: {cache_path}")
            except Exception as e:
                print(f" 删除失败 {cache_path}: {e}")

def keep_core_files():
    """保留核心文件"""
    print("\n保留的核心文件:")
    
    core_files = [
        'README.md',
        'requirements.txt',
        'config/model_config.yaml',
        'run_data_processing.py',
        'run_training.py', 
        'run_rlhf.py',
        'run_deployment.py',
        'train_with_feedback.py',
        'test_feedback_model.py',
        'src/ (源代码目录)',
        'notebooks/ (教程目录)'
    ]
    
    for file in core_files:
        print(f"   {file}")

def create_clean_readme():
    """创建清理后的README"""
    print("\n正在创建清理后的README...")
    
    clean_readme = """# 大语言模型学习项目

## 项目简介
这是一个完整的大语言模型学习项目，包含数据处理、模型训练、RLHF强化学习、模型部署等完整流程。

## 快速开始

### 1. 环境准备
```bash
pip install -r requirements.txt
```

### 2. 运行完整流程
```bash
# 数据处理
python run_data_processing.py

# 模型训练
python run_training.py

# RLHF训练
python run_rlhf.py

# 模型部署
python run_deployment.py

# 反馈训练
python train_with_feedback.py
```

### 3. 测试模型
```bash
python test_feedback_model.py
```

## 项目结构
```
├── src/                    # 源代码目录
├── notebooks/              # Jupyter教程
├── config/                 # 配置文件
├── run_*.py               # 运行脚本
├── requirements.txt       # 依赖包
└── README.md             # 项目说明
```

## 学习流程
1. **数据处理** - 下载和预处理训练数据
2. **模型训练** - 微调预训练模型
3. **RLHF训练** - 基于人类反馈的强化学习
4. **模型部署** - 创建Web界面和API
5. **反馈训练** - 基于用户反馈持续改进

## 作者
五更琉璃

## 日期
2025年9月7日
"""
    
    with open('README.md', 'w', encoding='utf-8') as f:
        f.write(clean_readme)
    
    print(" README.md 已更新")

def main():
    print(' 清理所有生成的文件')
    print('=' * 50)
    
    # 1. 清理目录
    cleanup_directories()
    
    # 2. 清理文件
    cleanup_files()
    
    # 3. 清理缓存
    cleanup_src_cache()
    
    # 4. 显示保留的文件
    keep_core_files()
    
    # 5. 创建清理后的README
    create_clean_readme()
    
    print('\n 清理完成!')
    print('=' * 50)
    print(' 现在您可以自己尝试运行项目:')
    print('  1. python run_data_processing.py  # 数据处理')
    print('  2. python run_training.py         # 模型训练')
    print('  3. python run_rlhf.py            # RLHF训练')
    print('  4. python run_deployment.py      # 模型部署')
    print('  5. python train_with_feedback.py # 反馈训练')
    print('')
    print(' 每个脚本都会生成相应的数据文件和模型文件')

if __name__ == "__main__":
    main()
