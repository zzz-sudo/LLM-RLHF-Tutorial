"""
RLHF完整流程

作者：五更琉璃
日期：2025年9月7日

实现完整的RLHF训练流程
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from typing import List, Dict, Any, Optional
import json
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from pathlib import Path

from .reward_model import RewardModel, HumanFeedbackCollector
from .ppo_trainer import PPOTrainer


class RLHFPipeline:
    """RLHF完整流程"""
    
    def __init__(self, 
                 model_name: str,
                 reward_model_name: str,
                 config: Dict[str, Any]):
        """
        初始化RLHF流程
        
        Args:
            model_name: 基础模型名称
            reward_model_name: 奖励模型名称
            config: 配置参数
        """
        self.model_name = model_name
        self.reward_model_name = reward_model_name
        self.config = config
        
        # 加载模型和分词器
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        self.model = AutoModelForCausalLM.from_pretrained(model_name)
        
        # 初始化奖励模型
        self.reward_model = RewardModel(reward_model_name)
        
        # 初始化反馈收集器
        self.feedback_collector = HumanFeedbackCollector()
        
        # 初始化PPO训练器
        self.ppo_trainer = PPOTrainer(
            model=self.model,
            tokenizer=self.tokenizer,
            reward_model=self.reward_model,
            config=config.get("ppo", {})
        )
        
        # 训练历史
        self.training_history = []
    
    def collect_initial_feedback(self, 
                                prompts: List[str],
                                num_responses_per_prompt: int = 4) -> None:
        """
        收集初始人类反馈
        
        Args:
            prompts: 输入提示列表
            num_responses_per_prompt: 每个提示的回复数量
        """
        print("开始收集初始人类反馈...")
        
        # 生成初始回复
        responses = self.ppo_trainer.generate_responses(
            prompts, 
            num_responses=num_responses_per_prompt
        )
        
        # 显示回复供人类评分
        for i, (prompt, result) in enumerate(zip(prompts, responses)):
            print(f"\\n=== 提示 {i+1} ===")
            print(f"提示: {prompt}")
            print("\\n回复选项:")
            
            response_scores = []
            for j, response in enumerate(result["responses"]):
                print(f"{j+1}. {response}")
                
                # 获取人类评分（这里用随机数模拟）
                score = float(input(f"请为回复 {j+1} 评分 (0-10): ") or "5.0")
                response_scores.append(score)
            
            # 收集反馈
            self.feedback_collector.collect_feedback(
                prompt=prompt,
                responses=result["responses"],
                scores=response_scores
            )
        
        print(f"\\n已收集 {len(prompts)} 个提示的反馈")
    
    def train_reward_model(self, 
                          train_ratio: float = 0.8,
                          num_epochs: int = 3) -> None:
        """
        训练奖励模型
        
        Args:
            train_ratio: 训练集比例
            num_epochs: 训练轮数
        """
        print("开始训练奖励模型...")
        
        # 获取反馈数据
        feedback_data = self.feedback_collector.load_feedback()
        if not feedback_data:
            print("没有找到反馈数据，请先收集反馈")
            return
        
        # 创建训练数据
        training_data = self.feedback_collector.create_training_data()
        
        # 划分训练和验证集
        split_idx = int(len(training_data) * train_ratio)
        train_data = training_data[:split_idx]
        val_data = training_data[split_idx:]
        
        print(f"训练数据: {len(train_data)} 条")
        print(f"验证数据: {len(val_data)} 条")
        
        # 训练奖励模型
        self.reward_model.train_reward_model(
            train_data=train_data,
            val_data=val_data,
            num_epochs=num_epochs,
            batch_size=self.config.get("reward_batch_size", 8),
            learning_rate=self.config.get("reward_learning_rate", 1e-5)
        )
        
        # 保存奖励模型
        self.reward_model.save_model("reward_model.pt")
        print("奖励模型训练完成")
    
    def load_reward_model(self, model_path: str) -> None:
        """
        加载预训练的奖励模型
        
        Args:
            model_path: 模型路径
        """
        self.reward_model = RewardModel.load_model(model_path)
        print(f"已加载奖励模型: {model_path}")
    
    def rlhf_training(self, 
                     prompts: List[str],
                     num_iterations: int = 50,
                     feedback_frequency: int = 10) -> None:
        """
        RLHF训练主循环
        
        Args:
            prompts: 训练提示列表
            num_iterations: 训练迭代次数
            feedback_frequency: 反馈收集频率
        """
        print("开始RLHF训练...")
        
        for iteration in range(num_iterations):
            print(f"\\n=== RLHF迭代 {iteration + 1}/{num_iterations} ===")
            
            # 生成回复
            responses = self.ppo_trainer.generate_responses(prompts)
            
            # 计算奖励
            all_rewards = []
            for result in responses:
                prompt = result["prompt"]
                response_list = result["responses"]
                
                rewards = self.reward_model.compute_rewards([prompt], [response_list])[0]
                all_rewards.append(rewards)
            
            # PPO更新
            stats = self.ppo_trainer.ppo_update(prompts, [r["responses"] for r in responses], all_rewards)
            
            # 记录训练历史
            self.training_history.append({
                "iteration": iteration + 1,
                **stats
            })
            
            # 打印进度
            print(f"损失: {stats['loss']:.4f}")
            print(f"策略损失: {stats['policy_loss']:.4f}")
            print(f"KL散度: {stats['kl_divergence']:.4f}")
            
            # 定期收集人类反馈
            if (iteration + 1) % feedback_frequency == 0:
                print("\\n收集人类反馈...")
                self.collect_initial_feedback(prompts[:5])  # 只对前5个提示收集反馈
                
                # 重新训练奖励模型
                self.train_reward_model()
            
            # 保存检查点
            if (iteration + 1) % 20 == 0:
                self.save_checkpoint(f"rlhf_checkpoint_iter_{iteration + 1}.pt")
        
        print("RLHF训练完成")
    
    def evaluate_model(self, test_prompts: List[str]) -> Dict[str, Any]:
        """
        评估模型
        
        Args:
            test_prompts: 测试提示列表
            
        Returns:
            评估结果
        """
        print("评估模型...")
        
        # 使用PPO训练器评估
        eval_results = self.ppo_trainer.evaluate(test_prompts)
        
        # 生成示例回复
        sample_responses = []
        for prompt in test_prompts[:3]:  # 只评估前3个提示
            responses = self.ppo_trainer.generate_responses([prompt], num_responses=2)
            sample_responses.append({
                "prompt": prompt,
                "responses": responses[0]["responses"]
            })
        
        eval_results["sample_responses"] = sample_responses
        
        return eval_results
    
    def plot_training_history(self, save_path: Optional[str] = None) -> None:
        """
        绘制训练历史
        
        Args:
            save_path: 保存路径
        """
        if not self.training_history:
            print("没有训练历史数据")
            return
        
        # 提取数据
        iterations = [h["iteration"] for h in self.training_history]
        losses = [h["loss"] for h in self.training_history]
        policy_losses = [h["policy_loss"] for h in self.training_history]
        kl_divs = [h["kl_divergence"] for h in self.training_history]
        
        # 创建图表
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        
        # 总损失
        axes[0, 0].plot(iterations, losses)
        axes[0, 0].set_title("总损失")
        axes[0, 0].set_xlabel("迭代次数")
        axes[0, 0].set_ylabel("损失")
        axes[0, 0].grid(True)
        
        # 策略损失
        axes[0, 1].plot(iterations, policy_losses)
        axes[0, 1].set_title("策略损失")
        axes[0, 1].set_xlabel("迭代次数")
        axes[0, 1].set_ylabel("策略损失")
        axes[0, 1].grid(True)
        
        # KL散度
        axes[1, 0].plot(iterations, kl_divs)
        axes[1, 0].set_title("KL散度")
        axes[1, 0].set_xlabel("迭代次数")
        axes[1, 0].set_ylabel("KL散度")
        axes[1, 0].grid(True)
        
        # 奖励分布（如果有的话）
        if "rewards" in self.training_history[0]:
            rewards = [h["rewards"] for h in self.training_history]
            axes[1, 1].plot(iterations, rewards)
            axes[1, 1].set_title("平均奖励")
            axes[1, 1].set_xlabel("迭代次数")
            axes[1, 1].set_ylabel("奖励")
            axes[1, 1].grid(True)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path)
            print(f"训练历史图表已保存到: {save_path}")
        else:
            plt.show()
    
    def save_checkpoint(self, save_path: str) -> None:
        """
        保存检查点
        
        Args:
            save_path: 保存路径
        """
        checkpoint = {
            "model_state_dict": self.model.state_dict(),
            "reward_model_state_dict": self.reward_model.state_dict(),
            "training_history": self.training_history,
            "config": self.config
        }
        
        torch.save(checkpoint, save_path)
        print(f"检查点已保存到: {save_path}")
    
    def load_checkpoint(self, load_path: str) -> None:
        """
        加载检查点
        
        Args:
            load_path: 加载路径
        """
        checkpoint = torch.load(load_path, map_location="cpu")
        
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.reward_model.load_state_dict(checkpoint["reward_model_state_dict"])
        self.training_history = checkpoint["training_history"]
        
        print(f"检查点已从 {load_path} 加载")
    
    def save_final_model(self, save_dir: str) -> None:
        """
        保存最终模型
        
        Args:
            save_dir: 保存目录
        """
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        
        # 保存主模型
        self.model.save_pretrained(save_path / "model")
        self.tokenizer.save_pretrained(save_path / "tokenizer")
        
        # 保存奖励模型
        self.reward_model.save_model(str(save_path / "reward_model.pt"))
        
        # 保存训练历史
        with open(save_path / "training_history.json", 'w', encoding='utf-8') as f:
            json.dump(self.training_history, f, ensure_ascii=False, indent=2)
        
        # 保存配置
        with open(save_path / "config.json", 'w', encoding='utf-8') as f:
            json.dump(self.config, f, ensure_ascii=False, indent=2)
        
        print(f"最终模型已保存到: {save_dir}")
    
    def run_complete_pipeline(self, 
                             prompts: List[str],
                             test_prompts: List[str],
                             num_iterations: int = 50) -> Dict[str, Any]:
        """
        运行完整的RLHF流程
        
        Args:
            prompts: 训练提示列表
            test_prompts: 测试提示列表
            num_iterations: 训练迭代次数
            
        Returns:
            最终评估结果
        """
        print("=== 开始完整RLHF流程 ===")
        
        # 1. 收集初始反馈
        self.collect_initial_feedback(prompts)
        
        # 2. 训练奖励模型
        self.train_reward_model()
        
        # 3. RLHF训练
        self.rlhf_training(prompts, num_iterations)
        
        # 4. 评估模型
        eval_results = self.evaluate_model(test_prompts)
        
        # 5. 绘制训练历史
        self.plot_training_history("rlhf_training_history.png")
        
        # 6. 保存最终模型
        self.save_final_model("models/rlhf_final")
        
        print("=== RLHF流程完成 ===")
        
        return eval_results
