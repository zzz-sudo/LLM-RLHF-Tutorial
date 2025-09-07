"""
模型部署

作者：五更琉璃
日期：2025年9月7日

提供模型部署和API服务功能
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
import uvicorn
import gradio as gr
import json
from pathlib import Path
import asyncio
from contextlib import asynccontextmanager


class GenerationRequest(BaseModel):
    """生成请求模型"""
    prompt: str
    max_length: int = 100
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 50
    repetition_penalty: float = 1.1
    do_sample: bool = True
    num_return_sequences: int = 1


class GenerationResponse(BaseModel):
    """生成响应模型"""
    generated_texts: List[str]
    generation_time: float
    model_info: Dict[str, Any]


class ChatRequest(BaseModel):
    """对话请求模型"""
    message: str
    history: List[List[str]] = []
    max_length: int = 200
    temperature: float = 0.7


class ChatResponse(BaseModel):
    """对话响应模型"""
    response: str
    history: List[List[str]]


class ModelDeployment:
    """模型部署类"""
    
    def __init__(self, 
                 model_path: str,
                 tokenizer_path: Optional[str] = None,
                 device: str = "cuda"):
        """
        初始化模型部署
        
        Args:
            model_path: 模型路径
            tokenizer_path: 分词器路径
            device: 设备
        """
        self.model_path = model_path
        self.tokenizer_path = tokenizer_path or model_path
        self.device = device
        
        # 加载模型和分词器
        self.model = None
        self.tokenizer = None
        self._load_model()
    
    def _load_model(self):
        """加载模型和分词器"""
        print(f"正在加载模型: {self.model_path}")
        
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.tokenizer_path)
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_path,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                device_map="auto" if self.device == "cuda" else None
            )
            
            if self.device == "cpu":
                self.model.to(self.device)
            
            self.model.eval()
            print("模型加载成功")
            
        except Exception as e:
            print(f"模型加载失败: {e}")
            raise
    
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
            max_length: 最大长度
            temperature: 温度参数
            top_p: Top-P参数
            top_k: Top-K参数
            repetition_penalty: 重复惩罚
            do_sample: 是否采样
            num_return_sequences: 返回序列数量
            
        Returns:
            生成的文本列表
        """
        inputs = self.tokenizer.encode(prompt, return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                inputs,
                max_length=max_length,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                repetition_penalty=repetition_penalty,
                do_sample=do_sample,
                num_return_sequences=num_return_sequences,
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id
            )
        
        generated_texts = []
        for output in outputs:
            generated_text = self.tokenizer.decode(
                output[inputs.shape[1]:],
                skip_special_tokens=True
            )
            generated_texts.append(generated_text)
        
        return generated_texts
    
    def chat(self, 
             message: str, 
             history: List[List[str]] = [],
             max_length: int = 200,
             temperature: float = 0.7) -> tuple[str, List[List[str]]]:
        """
        对话功能
        
        Args:
            message: 用户消息
            history: 对话历史
            max_length: 最大长度
            temperature: 温度参数
            
        Returns:
            (回复, 更新后的历史)
        """
        # 构建对话上下文
        context = ""
        for user_msg, bot_msg in history:
            context += f"用户: {user_msg}\\n助手: {bot_msg}\\n"
        
        context += f"用户: {message}\\n助手: "
        
        # 生成回复
        response = self.generate_text(
            context,
            max_length=max_length,
            temperature=temperature,
            num_return_sequences=1
        )[0]
        
        # 更新历史
        history.append([message, response])
        
        return response, history
    
    def create_fastapi_app(self) -> FastAPI:
        """创建FastAPI应用"""
        
        @asynccontextmanager
        async def lifespan(app: FastAPI):
            # 启动时加载模型
            yield
            # 关闭时清理资源
            pass
        
        app = FastAPI(
            title="大语言模型API",
            description="基于大语言模型的文本生成和对话API",
            version="1.0.0",
            lifespan=lifespan
        )
        
        # 添加CORS中间件
        app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )
        
        @app.get("/")
        async def root():
            return {"message": "大语言模型API服务正在运行"}
        
        @app.get("/health")
        async def health_check():
            return {"status": "healthy", "model_loaded": self.model is not None}
        
        @app.post("/generate", response_model=GenerationResponse)
        async def generate_text_api(request: GenerationRequest):
            try:
                import time
                start_time = time.time()
                
                generated_texts = self.generate_text(
                    prompt=request.prompt,
                    max_length=request.max_length,
                    temperature=request.temperature,
                    top_p=request.top_p,
                    top_k=request.top_k,
                    repetition_penalty=request.repetition_penalty,
                    do_sample=request.do_sample,
                    num_return_sequences=request.num_return_sequences
                )
                
                generation_time = time.time() - start_time
                
                return GenerationResponse(
                    generated_texts=generated_texts,
                    generation_time=generation_time,
                    model_info={
                        "model_path": self.model_path,
                        "device": self.device,
                        "vocab_size": self.tokenizer.vocab_size
                    }
                )
                
            except Exception as e:
                raise HTTPException(status_code=500, detail=str(e))
        
        @app.post("/chat", response_model=ChatResponse)
        async def chat_api(request: ChatRequest):
            try:
                response, history = self.chat(
                    message=request.message,
                    history=request.history,
                    max_length=request.max_length,
                    temperature=request.temperature
                )
                
                return ChatResponse(
                    response=response,
                    history=history
                )
                
            except Exception as e:
                raise HTTPException(status_code=500, detail=str(e))
        
        @app.get("/model_info")
        async def get_model_info():
            if self.model is None:
                raise HTTPException(status_code=500, detail="模型未加载")
            
            return {
                "model_path": self.model_path,
                "device": self.device,
                "vocab_size": self.tokenizer.vocab_size,
                "model_type": self.model.config.model_type,
                "max_position_embeddings": getattr(self.model.config, 'max_position_embeddings', 'N/A')
            }
        
        return app
    
    def create_gradio_interface(self) -> gr.Blocks:
        """创建Gradio界面"""
        
        def generate_text_interface(prompt, max_length, temperature, top_p, top_k):
            """文本生成界面"""
            if not prompt.strip():
                return "请输入提示文本"
            
            try:
                generated_texts = self.generate_text(
                    prompt=prompt,
                    max_length=max_length,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    num_return_sequences=1
                )
                return generated_texts[0]
            except Exception as e:
                return f"生成失败: {str(e)}"
        
        def chat_interface(message, history):
            """对话界面"""
            if not message.strip():
                return history, ""
            
            try:
                response, new_history = self.chat(message, history)
                return new_history, ""
            except Exception as e:
                return history, f"生成失败: {str(e)}"
        
        with gr.Blocks(title="大语言模型演示") as interface:
            gr.Markdown("# 大语言模型演示界面")
            
            with gr.Tabs():
                # 文本生成标签页
                with gr.Tab("文本生成"):
                    with gr.Row():
                        with gr.Column():
                            text_prompt = gr.Textbox(
                                label="输入提示",
                                placeholder="请输入您想要生成的文本提示...",
                                lines=3
                            )
                            
                            with gr.Row():
                                max_length = gr.Slider(
                                    minimum=10, maximum=500, value=100,
                                    label="最大长度"
                                )
                                temperature = gr.Slider(
                                    minimum=0.1, maximum=2.0, value=0.7,
                                    label="温度"
                                )
                            
                            with gr.Row():
                                top_p = gr.Slider(
                                    minimum=0.1, maximum=1.0, value=0.9,
                                    label="Top-P"
                                )
                                top_k = gr.Slider(
                                    minimum=1, maximum=100, value=50,
                                    label="Top-K"
                                )
                            
                            generate_btn = gr.Button("生成文本", variant="primary")
                        
                        with gr.Column():
                            generated_text = gr.Textbox(
                                label="生成结果",
                                lines=10,
                                interactive=False
                            )
                    
                    generate_btn.click(
                        generate_text_interface,
                        inputs=[text_prompt, max_length, temperature, top_p, top_k],
                        outputs=generated_text
                    )
                
                # 对话标签页
                with gr.Tab("对话"):
                    chatbot = gr.Chatbot(label="对话历史")
                    msg = gr.Textbox(
                        label="输入消息",
                        placeholder="请输入您的消息...",
                        lines=2
                    )
                    clear = gr.Button("清空对话")
                    
                    msg.submit(
                        chat_interface,
                        inputs=[msg, chatbot],
                        outputs=[chatbot, msg]
                    )
                    clear.click(lambda: ([], ""), outputs=[chatbot, msg])
                
                # 模型信息标签页
                with gr.Tab("模型信息"):
                    if self.model is not None:
                        model_info = {
                            "模型路径": self.model_path,
                            "设备": self.device,
                            "词汇表大小": self.tokenizer.vocab_size,
                            "模型类型": self.model.config.model_type,
                            "最大位置编码": getattr(self.model.config, 'max_position_embeddings', 'N/A')
                        }
                        
                        info_text = "\\n".join([f"{k}: {v}" for k, v in model_info.items()])
                        gr.Textbox(
                            value=info_text,
                            label="模型信息",
                            lines=10,
                            interactive=False
                        )
                    else:
                        gr.Textbox(
                            value="模型未加载",
                            label="模型信息",
                            interactive=False
                        )
        
        return interface
    
    def start_api_server(self, 
                        host: str = "0.0.0.0", 
                        port: int = 8000,
                        workers: int = 1):
        """
        启动API服务器
        
        Args:
            host: 主机地址
            port: 端口号
            workers: 工作进程数
        """
        app = self.create_fastapi_app()
        
        print(f"启动API服务器: http://{host}:{port}")
        uvicorn.run(app, host=host, port=port, workers=workers)
    
    def start_gradio_server(self, 
                           host: str = "0.0.0.0", 
                           port: int = 7860,
                           share: bool = False):
        """
        启动Gradio服务器
        
        Args:
            host: 主机地址
            port: 端口号
            share: 是否创建公共链接
        """
        interface = self.create_gradio_interface()
        
        print(f"启动Gradio服务器: http://{host}:{port}")
        interface.launch(
            server_name=host,
            server_port=port,
            share=share
        )
    
    def save_deployment_config(self, config_path: str):
        """
        保存部署配置
        
        Args:
            config_path: 配置文件路径
        """
        config = {
            "model_path": self.model_path,
            "tokenizer_path": self.tokenizer_path,
            "device": self.device,
            "api_config": {
                "host": "0.0.0.0",
                "port": 8000,
                "workers": 1
            },
            "gradio_config": {
                "host": "0.0.0.0",
                "port": 7860,
                "share": False
            }
        }
        
        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump(config, f, ensure_ascii=False, indent=2)
        
        print(f"部署配置已保存到: {config_path}")
    
    @classmethod
    def load_from_config(cls, config_path: str) -> "ModelDeployment":
        """
        从配置文件加载部署
        
        Args:
            config_path: 配置文件路径
            
        Returns:
            模型部署实例
        """
        with open(config_path, 'r', encoding='utf-8') as f:
            config = json.load(f)
        
        deployment = cls(
            model_path=config["model_path"],
            tokenizer_path=config.get("tokenizer_path"),
            device=config.get("device", "cuda")
        )
        
        return deployment
