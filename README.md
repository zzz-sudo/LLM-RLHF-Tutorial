# LLM-RLHF-Tutorial

## 项目简介

这是一个完整的大语言模型学习项目，包含数据处理、模型训练、RLHF强化学习、模型部署和反馈训练的全流程。通过这个项目，您可以系统学习如何获取、训练并优化大语言模型，最终得到属于自己的定制化模型。

## 作者信息

- **作者**: 五更琉璃
- **日期**: 2025年9月7日
- **Python版本**: 3.9+

## 项目结构

```
LLMs/
├── src/                          # 源代码目录
│   ├── data_processing/          # 数据处理模块
│   ├── model_utils/              # 模型工具模块
│   ├── training/                 # 训练模块
│   ├── rlhf/                     # RLHF模块
│   └── evaluation/               # 评估模块
├── notebooks/                    # Jupyter教程
├── config/                       # 配置文件
├── data/                         # 数据目录
│   ├── raw/                      # 原始数据
│   └── processed/                # 处理后数据
├── models/                       # 模型目录
│   ├── pretrained/               # 预训练模型
│   ├── finetuned/                # 微调模型
│   ├── rlhf/                     # RLHF模型
│   └── feedback_trained/         # 反馈训练模型
├── deployment/                   # 部署配置
├── run_*.py                      # 运行脚本
└── requirements.txt              # 依赖包
```

## 完整训练流程

### 第一步：数据处理

**运行命令**:
```bash
python run_data_processing.py
```

**功能**:
- 下载预训练模型 (DistilGPT-2)
- 创建训练数据集
- 生成人类反馈数据

**生成的文件**:
- `models/pretrained/distilgpt2/` - 预训练模型 (656MB)
- `data/processed/train.jsonl` - 训练数据 (800条)
- `data/processed/validation.jsonl` - 验证数据 (100条)
- `data/processed/test.jsonl` - 测试数据 (100条)
- `data/processed/human_feedback.json` - 人类反馈数据 (32条)

**运行结果**:
```
=== 数据处理模块 ===
正在创建示例训练数据...
✓ 训练数据: 800 条
✓ 验证数据: 100 条
✓ 测试数据: 100 条

正在下载预训练模型...
正在下载 distilgpt2 模型...
✓ 模型已保存到: models/pretrained/distilgpt2

正在创建人类反馈数据...
✓ 人类反馈数据: 32 条

=== 数据处理完成 ===
```

### 第二步：模型微调训练

**运行命令**:
```bash
python run_training.py
```

**功能**:
- 基于预训练模型进行微调
- 使用问答对数据进行训练
- 包含训练和验证过程

**生成的文件**:
- `models/finetuned/` - 微调后的模型 (1.3GB)

**运行结果**:
```
=== 模型微调训练 ===
正在加载模型和分词器...
✓ 模型已加载到CPU

开始模型训练...
✓ 加载了 800 条训练数据
✓ 加载了 100 条训练数据
训练数据: 800 条
验证数据: 100 条
训练轮数: 2
学习率: 5e-05
开始训练...

{'loss': 3.2857, 'grad_norm': 7.808938503265381, 'learning_rate': 9e-06, 'epoch': 0.05}
{'loss': 3.0508, 'grad_norm': 8.999031066894531, 'learning_rate': 1.9e-05, 'epoch': 0.1}
...
{'loss': 0.0535, 'grad_norm': 1.0817294120788574, 'learning_rate': 1.4285714285714287e-07, 'epoch': 2.0}

{'train_runtime': 737.325, 'train_samples_per_second': 2.17, 'train_steps_per_second': 0.543, 'train_loss': 0.5763232289254665, 'epoch': 2.0}

100%|███████████████████████████████████████████████████████████████████| 400/400 [12:07<00:00,  1.82s/it] 
✓ 训练完成
✓ 模型已保存到: models/finetuned

测试训练后的模型...
模型回答测试:

问题 1: 什么是人工智能？
回答: 人工智能是计算机科学的一个分支，致力于创建能...

问题 2: 机器学习是什么？
回答: 机器学习是人工智能的一个子领域，通过算法让计算...

=== 微调训练完成 ===
```

### 第三步：RLHF强化学习训练

**运行命令**:
```bash
python run_rlhf.py
```

**功能**:
- 创建奖励模型
- 使用PPO算法进行强化学习
- 基于人类反馈优化模型

**生成的文件**:
- `models/rlhf/` - RLHF训练后的模型 (317MB)

**运行结果**:
```
=== RLHF模块运行 ===
正在加载基础模型: models/finetuned
正在创建人类反馈数据...
✓ 人类反馈数据已保存到: data\processed\human_feedback.json
正在创建奖励模型...
正在训练奖励模型...

Epoch 1/5, Loss: 0.3805
Epoch 2/5, Loss: 0.0000
Epoch 3/5, Loss: 0.0000
Epoch 4/5, Loss: 0.0000
Epoch 5/5, Loss: 0.0000
正在创建PPO训练器...
开始RLHF训练...

RLHF Epoch 1/3
训练损失: 1.6043
平均奖励: 0.5200
示例 1:
  问题: 什么是人工智能？
  回答: 什么是人工智能？ 回答: 区器能是计算机科学的一个分支，通过算法让计算机从数据中学习模式，无...      
  奖励: 0.600
示例 2:
  问题: 机器学习是什么？
  回答: 机器学习是什么？ 回答: 区器学习是人工智能的一个子领域，通过算法让计算机从数据中学习模式，无...    
  奖励: 0.700

RLHF Epoch 2/3
训练损失: 1.8604
平均奖励: 0.4400

RLHF Epoch 3/3
训练损失: 1.6981
平均奖励: 0.4600

✓ RLHF训练完成，模型已保存到: models/rlhf
=== RLHF模块完成 ===
```

### 第四步：模型部署

**运行命令**:
```bash
python run_deployment.py
```

**功能**:
- 创建REST API服务
- 启动Gradio Web界面
- 提供模型推理服务

**生成的文件**:
- `deployment/config.json` - 部署配置
- `.gradio/flagged/` - 用户反馈收集目录

**运行结果**:
```
=== 模型部署模块运行 ===
正在加载模型: models/rlhf
✓ 模型加载完成
✓ 部署配置已保存到: deployment\config.json
正在创建Gradio界面...
✓ Gradio界面创建成功
启动Gradio界面...
正在启动API服务器...
正在启动服务器: http://127.0.0.1:5000
正在测试API接口...
API接口:
  GET  /health - 健康检查
  POST /predict - 文本生成
  GET  /model_info - 模型信息
使用示例:
  curl -X POST http://127.0.0.1:5000/predict \
    -H "Content-Type: application/json" \
    -d '{"prompt": "什么是人工智能？"}'
 * Serving Flask app 'run_deployment'
 * Debug mode: off
WARNING: This is a development server. Do not use it in a production deployment. Use a production WSGI server instead.
 * Running on http://127.0.0.1:5000
Press CTRL+C to quit
健康检查: 200 - {'model_loaded': True, 'status': 'healthy', 'timestamp': 1757199994.110044}
模型信息: 200 - {'cuda_available': False, 'device': 'cpu', 'model_loaded': True, 'model_path': 'models/rlhf'}
=== 模型部署模块完成 ===
```

**可用的服务**:
- **API服务器**: http://127.0.0.1:5000
- **Gradio界面**: http://127.0.0.1:7860

### 第五步：反馈训练

**运行命令**:
```bash
python train_with_feedback.py
```

**功能**:
- 基于用户反馈数据重新训练模型
- 实现完整的RLHF反馈循环
- 持续优化模型质量

**生成的文件**:
- `models/feedback_trained/` - 基于反馈训练的模型

**运行结果**:
```
=== 基于反馈数据的模型训练 ===
正在加载反馈数据...
✓ 反馈数据统计:
  总数据量: 5 条
  高权重数据: 5 条
  低权重数据: 0 条

正在设置模型和分词器...
✓ 使用模型: models/finetuned
✓ 模型已加载到CPU

开始基于反馈数据的训练...
✓ 加载了 5 条反馈训练数据
开始训练...
训练数据: 5 条
训练轮数: 3
学习率: 5e-06

{'loss': 0.4387, 'grad_norm': 4.585301876068115, 'learning_rate': 2.0000000000000003e-06, 'epoch': 2.8}   
{'train_runtime': 14.8418, 'train_samples_per_second': 1.011, 'train_steps_per_second': 0.404, 'train_loss': 0.3747721804926793, 'epoch': 3.0}

100%|███████████████████████████████████████████████████████████████████████| 6/6 [00:09<00:00,  1.51s/it] 
✓ 训练完成
✓ 模型已保存到: models/feedback_trained

测试基于反馈训练的模型...
模型回答测试:

问题 1: 什么是人工智能？
回答: 人工智能是计算机科学的一个分支，致力于创建能...

问题 2: 机器学习是什么？
回答: 机器学习是人工智能的一个子领域，通过算法让计算...

=== 反馈训练完成 ===
```

## 文件位置总结

### 模型文件
- `models/pretrained/distilgpt2/` - 预训练模型 (656MB)
- `models/finetuned/` - 微调模型 (1.3GB)
- `models/rlhf/` - RLHF模型 (317MB)
- `models/feedback_trained/` - 反馈训练模型

### 数据文件
- `data/processed/train.jsonl` - 训练数据 (800条)
- `data/processed/validation.jsonl` - 验证数据 (100条)
- `data/processed/test.jsonl` - 测试数据 (100条)
- `data/processed/human_feedback.json` - 人类反馈数据 (32条)

### 配置文件
- `config/model_config.yaml` - 模型配置
- `deployment/config.json` - 部署配置
- `requirements.txt` - 依赖包列表

### 用户反馈
- `.gradio/flagged/dataset1.csv` - 用户反馈收集文件

## 技术特点

### 数据处理
- 支持多种数据格式 (JSON, JSONL)
- 自动数据清洗和预处理
- 智能数据分割和验证

### 模型训练
- 基于Hugging Face Transformers
- 支持GPU加速训练
- 完整的训练监控和日志

### RLHF训练
- 奖励模型训练
- PPO算法实现
- 人类反馈集成

### 模型部署
- REST API服务
- Gradio Web界面
- 用户反馈收集

## 学习价值

通过这个项目，您可以学习到：

1. **大语言模型基础** - 理解LLM的工作原理和架构
2. **数据处理技术** - 掌握文本清洗、分词、格式转换
3. **模型训练方法** - 学会微调、超参数调优、训练监控
4. **强化学习应用** - 理解RLHF的原理和实现
5. **模型部署实践** - 掌握API设计、Web界面开发
6. **反馈循环机制** - 实现持续改进的模型优化

## 快速开始

### 环境准备
```bash
pip install -r requirements.txt
```

### 运行完整流程
```bash
# 1. 数据处理
python run_data_processing.py

# 2. 模型训练
python run_training.py

# 3. RLHF训练
python run_rlhf.py

# 4. 模型部署
python run_deployment.py

# 5. 反馈训练
python train_with_feedback.py
```

### 测试模型
```bash
python test_feedback_model.py
```

## 注意事项

1. **硬件要求**: 建议使用GPU进行训练，CPU训练会较慢
2. **内存需求**: 至少需要8GB内存
3. **存储空间**: 模型文件总计约5GB
4. **网络连接**: 首次运行需要下载预训练模型


