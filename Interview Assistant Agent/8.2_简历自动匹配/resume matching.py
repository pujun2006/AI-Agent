import os
import time
import logging
import random
from typing import Callable, Dict, Any
from functools import wraps

import numpy as np
import pandas as pd
from dotenv import load_dotenv

from langchain_community.chat_models import ChatTongyi
from langchain_core.messages import HumanMessage, SystemMessage

# 1. 加载环境变量 (.env)
load_dotenv()

# 2. 配置日志记录器
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# 3. 初始化通义千问客户端
llm = ChatTongyi(
    model=os.getenv("LLM_MODEL_ID", "qwen-max"),
    dashscope_api_key=os.getenv("LLM_API_KEY") or os.getenv("DASHSCOPE_API_KEY"),
    temperature=0.2  # 保持生成稳定
)


class NLPProcessor:
    """NLP 模块：负责文本向量化与相似度计算"""

    def __init__(self):
        logging.info("Initializing NLP Processor...")

    def encode_text(self, text: str) -> np.ndarray:
        """模拟生成单位规范化向量（Unit Vector）"""
        # 产生随机向量并进行 L2 归一化，使其模长为 1
        vec = np.random.rand(768)
        return vec / np.linalg.norm(vec)

    def cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """计算两个归一化向量的余弦相似度（结果在 0~1 之间）"""
        return float(np.dot(vec1, vec2))

    def semantic_similarity(self, text1: str, text2: str) -> float:
        """基于向量计算语义相似度"""
        v1 = self.encode_text(text1)
        v2 = self.encode_text(text2)
        score = self.cosine_similarity(v1, v2)
        logging.info(f"Calculated semantic similarity: {score:.2f}")
        return score


class ResumeMatcher:
    """简历匹配模块：结合 NLP 相似度计算与通义千问报告生成"""

    def __init__(self, job_description: str, resumes: pd.DataFrame):
        self.job_description = job_description
        self.resumes = resumes
        self.nlp = NLPProcessor()

    def calculate_match_score(self, resume: pd.Series) -> float:
        """计算职位与简历的综合匹配分数（结果在 0~1 范围）"""
        job_vector = self.nlp.encode_text(self.job_description)
        resume_vector = self.nlp.encode_text(resume["summary"])

        # 1. 个人简介与 JD 的余弦相似度
        summary_sim = self.nlp.cosine_similarity(job_vector, resume_vector)
        # 2. 技能与 JD 的语义相似度
        skill_sim = self.nlp.semantic_similarity(resume["skills"], self.job_description)

        # 综合加权评分 (0.7 * 简介相似度 + 0.3 * 技能相似度)
        score = 0.7 * summary_sim + 0.3 * skill_sim
        logging.info(f"Calculated match score for {resume['name']}: {score:.2f}")
        return round(score, 4)

    def generate_ai_match_report(self, resume: pd.Series, score: float) -> str:
        """调用通义千问大模型生成真实、专业的候选人匹配分析报告"""
        system_prompt = (
            "你是一位资深的 HR 招聘专家。请根据候选人的简历信息、岗位要求及匹配度得分，"
            "生成一份简短、专业的中文匹配分析报告（100字以内）。"
        )
        user_prompt = f"""
        岗位要求：{self.job_description}
        候选人姓名：{resume['name']}
        个人简介：{resume['summary']}
        掌握技能：{resume['skills']}
        匹配度得分：{score * 100:.1f} 分

        请给出对该候选人的评估报告：
        """
        try:
            response = llm.invoke([
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt)
            ])
            return response.content.strip()
        except Exception as e:
            logging.error(f"调用通义千问生成报告失败: {e}")
            return f"候选人 {resume['name']} 得分为 {score * 100:.1f}，具备 {resume['skills']} 相关技能。"

    def match_resumes(self) -> pd.DataFrame:
        """对所有简历进行匹配并生成大模型评估报告"""
        results = []
        for _, resume in self.resumes.iterrows():
            score = self.calculate_match_score(resume)
            # 传入真实的计算分数 score
            report = self.generate_ai_match_report(resume, score)
            results.append({
                "name": resume["name"],
                "score": score,
                "report": report
            })

        return pd.DataFrame(results).sort_values(by="score", ascending=False)


# 性能监控装饰器
def performance_monitor(func: Callable) -> Callable:
    @wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        elapsed = time.time() - start_time
        logging.info(f"{func.__name__} executed in {elapsed:.2f}s")
        return result

    return wrapper


@performance_monitor
def main():
    job_description = "软件开发工程师岗位，要求熟悉Python、机器学习和数据分析。"
    resumes = pd.DataFrame([
        {"name": "Alice", "summary": "具有五年Python开发经验和数据分析背景", "skills": "Python, Data Analysis"},
        {"name": "Bob", "summary": "机器学习专家，精通深度学习和大数据处理", "skills": "Machine Learning, Big Data"},
        {"name": "Charlie", "summary": "熟悉SQL和数据可视化工具，具备项目管理经验", "skills": "SQL, Project Management"}
    ])

    matcher = ResumeMatcher(job_description, resumes)
    results = matcher.match_resumes()

    print("\n=== 最终匹配与 AI 评估结果 ===\n")
    for _, row in results.iterrows():
        print(f"姓名: {row['name']} | 匹配分: {row['score']:.4f}")
        print(f"评估报告:\n{row['report']}\n" + "-" * 50)


if __name__ == "__main__":
    main()
