#!/usr/bin/env python3
"""
模型部署模块运行脚本

作者：五更琉璃
日期：2025年9月7日

实现模型部署和API服务
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import json
from pathlib import Path
from flask import Flask, request, jsonify
import threading
import time

class ModelServer:
    """模型服务器"""
    def __init__(self, model_path="models/rlhf"):
        self.model_path = model_path
        self.model = None
        self.tokenizer = None
        self.app = Flask(__name__)
        self.setup_routes()
        
    def load_model(self):
        """加载模型"""
        print(f"正在加载模型: {self.model_path}")
        
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(self.model_path, local_files_only=True)
        
        if torch.cuda.is_available():
            self.model = self.model.cuda()
            print(" 模型已移动到GPU")
        
        print(" 模型加载完成")
    
    def generate_response(self, prompt, max_length=150, temperature=0.7):
        """生成回答"""
        if self.model is None or self.tokenizer is None:
            return "模型未加载"
        
        self.model.eval()
        
        inputs = self.tokenizer.encode(prompt, return_tensors='pt')
        if torch.cuda.is_available():
            inputs = inputs.cuda()
        
        with torch.no_grad():
            outputs = self.model.generate(
                inputs,
                max_length=max_length,
                temperature=temperature,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                top_p=0.9,
                top_k=50
            )
        
        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return response
    
    def setup_routes(self):
        """设置API路由"""
        
        @self.app.route('/health', methods=['GET'])
        def health_check():
            """健康检查"""
            return jsonify({
                "status": "healthy",
                "model_loaded": self.model is not None,
                "timestamp": time.time()
            })
        
        @self.app.route('/predict', methods=['POST'])
        def predict():
            """预测接口"""
            try:
                data = request.get_json()
                prompt = data.get('prompt', '')
                max_length = data.get('max_length', 150)
                temperature = data.get('temperature', 0.7)
                
                if not prompt:
                    return jsonify({"error": "prompt不能为空"}), 400
                
                response = self.generate_response(prompt, max_length, temperature)
                
                return jsonify({
                    "prompt": prompt,
                    "response": response,
                    "timestamp": time.time()
                })
                
            except Exception as e:
                return jsonify({"error": str(e)}), 500
        
        @self.app.route('/model_info', methods=['GET'])
        def model_info():
            """模型信息"""
            return jsonify({
                "model_path": self.model_path,
                "model_loaded": self.model is not None,
                "cuda_available": torch.cuda.is_available(),
                "device": "cuda" if torch.cuda.is_available() and self.model is not None else "cpu"
            })
    
    def run_server(self, host='127.0.0.1', port=5000, debug=False):
        """运行服务器"""
        print(f"正在启动服务器: http://{host}:{port}")
        print("API接口:")
        print("  GET  /health - 健康检查")
        print("  POST /predict - 文本生成")
        print("  GET  /model_info - 模型信息")
        print("")
        print("使用示例:")
        print('  curl -X POST http://127.0.0.1:5000/predict \\')
        print('    -H "Content-Type: application/json" \\')
        print('    -d \'{"prompt": "什么是人工智能？"}\'')
        
        self.app.run(host=host, port=port, debug=debug)

def create_gradio_interface():
    """创建Gradio界面"""
    try:
        import gradio as gr
        
        # 加载模型
        model_path = "models/rlhf"
        tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True)
        
        if torch.cuda.is_available():
            model = model.cuda()
        
        def generate_text(prompt, max_length, temperature):
            """生成文本"""
            model.eval()
            
            inputs = tokenizer.encode(prompt, return_tensors='pt')
            if torch.cuda.is_available():
                inputs = inputs.cuda()
            
            with torch.no_grad():
                outputs = model.generate(
                    inputs,
                    max_length=max_length,
                    temperature=temperature,
                    do_sample=True,
                    pad_token_id=tokenizer.eos_token_id,
                    eos_token_id=tokenizer.eos_token_id
                )
            
            response = tokenizer.decode(outputs[0], skip_special_tokens=True)
            return response
        
        def process_feedback(prompt, response, feedback):
            """处理用户反馈"""
            import json
            from pathlib import Path
            import datetime
            
            # 使用奖励模型计算质量分数
            def calculate_quality_score(prompt, response, feedback):
                """使用奖励模型计算质量分数"""
                try:
                    # 尝试使用训练好的奖励模型
                    from transformers import AutoTokenizer, AutoModelForSequenceClassification
                    import torch
                    
                    # 加载奖励模型（如果存在）
                    reward_model_path = "models/reward_model"
                    if Path(reward_model_path).exists():
                        reward_tokenizer = AutoTokenizer.from_pretrained(reward_model_path, local_files_only=True)
                        reward_model = AutoModelForSequenceClassification.from_pretrained(reward_model_path, local_files_only=True)
                        
                        # 准备输入
                        text = f"问题: {prompt} 回答: {response}"
                        inputs = reward_tokenizer(text, return_tensors='pt', truncation=True, max_length=512)
                        
                        if torch.cuda.is_available():
                            inputs = {k: v.cuda() for k, v in inputs.items()}
                            reward_model = reward_model.cuda()
                        
                        # 计算奖励分数
                        with torch.no_grad():
                            outputs = reward_model(**inputs)
                            reward_score = torch.sigmoid(outputs.logits).item()
                        
                        return reward_score
                    else:
                        # 如果没有奖励模型，使用规则计算
                        return calculate_rule_based_score(prompt, response, feedback)
                        
                except Exception as e:
                    print(f"奖励模型计算失败: {e}")
                    # 回退到规则计算
                    return calculate_rule_based_score(prompt, response, feedback)
            
            def calculate_rule_based_score(prompt, response, feedback):
                """基于规则的分数计算（备用方案）"""
                base_score = 0.9 if feedback == 'good' else 0.1
                
                # 基于回答长度的调整
                response_length = len(response)
                if 20 <= response_length <= 200:
                    length_bonus = 0.1
                elif 10 <= response_length < 20 or 200 < response_length <= 300:
                    length_bonus = 0.05
                else:
                    length_bonus = -0.1
                
                # 基于关键词的调整
                keywords = ['人工智能', '机器学习', '深度学习', '神经网络', '算法', '数据', '模型', '技术', '应用']
                keyword_bonus = 0
                for keyword in keywords:
                    if keyword in response:
                        keyword_bonus += 0.02
                
                # 基于重复内容的惩罚
                words = response.split()
                if len(words) > 0:
                    unique_ratio = len(set(words)) / len(words)
                    if unique_ratio < 0.6:
                        repetition_penalty = -0.2
                    else:
                        repetition_penalty = 0
                else:
                    repetition_penalty = -0.3
                
                # 计算最终分数
                final_score = base_score + length_bonus + keyword_bonus + repetition_penalty
                return max(0.0, min(1.0, final_score))
            
            # 创建反馈数据
            quality_score = calculate_quality_score(prompt, response, feedback)
            feedback_data = {
                'prompt': prompt,
                'response': response,
                'feedback': feedback,
                'timestamp': datetime.datetime.now().isoformat(),
                'quality_score': quality_score
            }
            
            # 保存到文件
            feedback_file = Path('data/processed/user_feedback.jsonl')
            feedback_file.parent.mkdir(parents=True, exist_ok=True)
            
            with open(feedback_file, 'a', encoding='utf-8') as f:
                f.write(json.dumps(feedback_data, ensure_ascii=False) + '\n')
            
            # 如果收集到足够反馈，自动触发模型改进
            feedback_count = sum(1 for _ in open(feedback_file, 'r', encoding='utf-8'))
            if feedback_count >= 5:  # 收集5条反馈后自动改进
                print(f"收集到 {feedback_count} 条反馈，开始自动改进模型...")
                auto_improve_model()
            
            return f"反馈已保存！当前收集到 {feedback_count} 条反馈。"
        
        def auto_improve_model():
            """自动改进模型"""
            try:
                import subprocess
                import sys
                print("正在自动运行反馈训练...")
                result = subprocess.run([sys.executable, "train_with_feedback.py"], 
                                      capture_output=True, text=True, timeout=300)
                if result.returncode == 0:
                    print("模型自动改进完成！")
                else:
                    print(f"模型改进失败: {result.stderr}")
            except Exception as e:
                print(f"自动改进出错: {e}")
        
        # 创建带反馈功能的Gradio界面
        with gr.Blocks(title="大语言模型问答系统") as interface:
            gr.Markdown("# 大语言模型问答系统")
            gr.Markdown("基于RLHF训练的大语言模型，可以回答人工智能相关问题")
            
            with gr.Row():
                with gr.Column():
                    prompt = gr.Textbox(label="输入问题", placeholder="请输入您的问题...")
                    max_length = gr.Slider(minimum=50, maximum=300, value=150, label="最大长度")
                    temperature = gr.Slider(minimum=0.1, maximum=2.0, value=0.7, label="温度")
                    generate_btn = gr.Button("生成回答", variant="primary")
                
                with gr.Column():
                    response = gr.Textbox(label="模型回答", lines=6)
                    feedback = gr.Radio(choices=["good", "bad"], label="反馈评价", value=None)
                    submit_feedback_btn = gr.Button("提交反馈", variant="secondary")
                    feedback_status = gr.Textbox(label="反馈状态", interactive=False)
            
            # 示例问题
            gr.Markdown("### 示例问题")
            examples = gr.Examples(
                examples=[
                    ["什么是人工智能？"],
                    ["机器学习是什么？"],
                    ["深度学习使用什么技术？"],
                    ["自然语言处理的应用有哪些？"],
                    ["计算机视觉的作用是什么？"]
                ],
                inputs=[prompt]
            )
            
            # 事件绑定
            generate_btn.click(
                fn=generate_text,
                inputs=[prompt, max_length, temperature],
                outputs=[response]
            )
            
            submit_feedback_btn.click(
                fn=process_feedback,
                inputs=[prompt, response, feedback],
                outputs=[feedback_status]
            )
        
        return interface
        
    except ImportError:
        print("Gradio未安装，跳过Gradio界面创建")
        return None

def test_api():
    """测试API接口"""
    import requests
    import time
    
    print("正在测试API接口...")
    
    # 等待服务器启动
    time.sleep(2)
    
    base_url = "http://127.0.0.1:5000"
    
    try:
        # 测试健康检查
        response = requests.get(f"{base_url}/health")
        print(f"健康检查: {response.status_code} - {response.json()}")
        
        # 测试模型信息
        response = requests.get(f"{base_url}/model_info")
        print(f"模型信息: {response.status_code} - {response.json()}")
        
        # 测试预测接口
        test_data = {
            "prompt": "什么是人工智能？",
            "max_length": 100,
            "temperature": 0.7
        }
        
        response = requests.post(f"{base_url}/predict", json=test_data)
        print(f"预测接口: {response.status_code}")
        if response.status_code == 200:
            result = response.json()
            print(f"问题: {result['prompt']}")
            print(f"回答: {result['response'][:100]}...")
        
    except Exception as e:
        print(f"API测试失败: {e}")

def main():
    print('=== 模型部署模块运行 ===')
    
    # 创建模型服务器
    server = ModelServer()
    
    # 加载模型
    server.load_model()
    
    # 创建部署目录
    deployment_dir = Path('deployment')
    deployment_dir.mkdir(exist_ok=True)
    
    # 保存部署配置
    config = {
        "model_path": "models/rlhf",
        "api_host": "127.0.0.1",
        "api_port": 5000,
        "max_length": 150,
        "temperature": 0.7
    }
    
    with open(deployment_dir / 'config.json', 'w', encoding='utf-8') as f:
        json.dump(config, f, ensure_ascii=False, indent=2)
    
    print(f" 部署配置已保存到: {deployment_dir / 'config.json'}")
    
    # 创建Gradio界面
    print("正在创建Gradio界面...")
    gradio_interface = create_gradio_interface()
    
    if gradio_interface:
        print("✓ Gradio界面创建成功")
        print("启动Gradio界面...")
        gradio_interface.launch(share=False, server_name="127.0.0.1", server_port=7860)
    else:
        print("跳过Gradio界面")
    
    # 启动API服务器（在后台线程中）
    print("正在启动API服务器...")
    server_thread = threading.Thread(target=server.run_server, daemon=True)
    server_thread.start()
    
    # 测试API
    test_api()
    
    print('=== 模型部署模块完成 ===')
    print('')
    print(' 生成的文件:')
    print('  - deployment/config.json (部署配置)')
    print('')
    print(' 部署服务:')
    print('  - API服务器: http://127.0.0.1:5000')
    print('  - Gradio界面: http://127.0.0.1:7860')
    print('')
    print(' 部署功能:')
    print('  - REST API接口')
    print('  - Web界面')

if __name__ == "__main__":
    main()
