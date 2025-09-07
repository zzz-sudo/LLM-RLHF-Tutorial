#!/usr/bin/env python3
"""
模型部署脚本

作者：五更琉璃
日期：2025年9月7日

用于部署训练好的模型
"""

import sys
import os
from pathlib import Path
import argparse

# 添加项目根目录到Python路径
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from src.evaluation import ModelDeployment


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="部署大语言模型")
    parser.add_argument("--model_path", type=str, required=True, help="模型路径")
    parser.add_argument("--tokenizer_path", type=str, help="分词器路径（可选）")
    parser.add_argument("--device", type=str, default="cuda", help="设备")
    parser.add_argument("--mode", type=str, choices=["api", "gradio", "both"], default="both", help="部署模式")
    parser.add_argument("--api_host", type=str, default="0.0.0.0", help="API主机地址")
    parser.add_argument("--api_port", type=int, default=8000, help="API端口")
    parser.add_argument("--gradio_host", type=str, default="0.0.0.0", help="Gradio主机地址")
    parser.add_argument("--gradio_port", type=int, default=7860, help="Gradio端口")
    parser.add_argument("--share", action="store_true", help="创建Gradio公共链接")
    
    args = parser.parse_args()
    
    # 创建模型部署
    print("正在初始化模型部署...")
    deployment = ModelDeployment(
        model_path=args.model_path,
        tokenizer_path=args.tokenizer_path,
        device=args.device
    )
    
    # 保存部署配置
    deployment.save_deployment_config("deployment_config.json")
    
    if args.mode in ["api", "both"]:
        print(f"启动API服务器: http://{args.api_host}:{args.api_port}")
        print("API端点:")
        print(f"  - 健康检查: GET /health")
        print(f"  - 文本生成: POST /generate")
        print(f"  - 对话: POST /chat")
        print(f"  - 模型信息: GET /model_info")
        
        if args.mode == "api":
            deployment.start_api_server(
                host=args.api_host,
                port=args.api_port
            )
    
    if args.mode in ["gradio", "both"]:
        print(f"启动Gradio服务器: http://{args.gradio_host}:{args.gradio_port}")
        
        if args.mode == "gradio":
            deployment.start_gradio_server(
                host=args.gradio_host,
                port=args.gradio_port,
                share=args.share
            )
    
    if args.mode == "both":
        print("\\n同时启动API和Gradio服务器...")
        print("注意: 在同时模式下，请手动启动另一个服务")
        
        # 启动Gradio（在后台）
        import threading
        gradio_thread = threading.Thread(
            target=deployment.start_gradio_server,
            kwargs={
                "host": args.gradio_host,
                "port": args.gradio_port,
                "share": args.share
            }
        )
        gradio_thread.daemon = True
        gradio_thread.start()
        
        # 启动API（主线程）
        deployment.start_api_server(
            host=args.api_host,
            port=args.api_port
        )


if __name__ == "__main__":
    main()
