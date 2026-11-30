import asyncio
import os
import random
import threading
import time
from functools import wraps
from typing import Dict, Any

from dotenv import load_dotenv
from langchain_community.chat_models import ChatTongyi
from langchain_core.messages import HumanMessage, SystemMessage

# 1. 加载环境变量 (.env)
load_dotenv()

# 2. 初始化通义千问客户端
llm = ChatTongyi(
    model=os.getenv("LLM_MODEL_ID", "qwen-max"),
    dashscope_api_key=os.getenv("LLM_API_KEY") or os.getenv("DASHSCOPE_API_KEY"),
    temperature=0.7
)


class APIError(Exception):
    """API 错误类，用于 API 请求失败的情况。"""
    pass


def retry(retries: int = 3, delay: float = 2.0):
    """重试逻辑装饰器：出现异常时尝试多次运行。"""

    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            for attempt in range(retries):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    print(f"--> 第 {attempt + 1} 次尝试失败: {e}")
                    if attempt < retries - 1:
                        time.sleep(delay)
            raise APIError(f"经过 {retries} 次重试后请求仍然失败。")

        return wrapper

    return decorator


class InterviewScheduler:
    """负责面试计划的类，支持线程安全的多线程并发安排。"""

    def __init__(self):
        self.schedule: Dict[str, str] = {}
        self._lock = threading.Lock()  # 引入线程锁确保字典并发写入安全

    def add_schedule(self, candidate: str, time_slot: str):
        """线程安全地将面试安排加入计划表中。"""
        with self._lock:
            self.schedule[candidate] = time_slot
            print(f"已排程: {candidate} -> {time_slot}")

    def get_schedule(self, candidate: str) -> str:
        """查询候选人的面试安排。"""
        return self.schedule.get(candidate, "未找到该候选人的面试安排")

    def async_schedule(self, candidates: Dict[str, str]):
        """多线程并发安排候选人的面试。"""
        threads = []
        for candidate, slot in candidates.items():
            t = threading.Thread(target=self.add_schedule, args=(candidate, slot))
            threads.append(t)
            t.start()
        for t in threads:
            t.join()


class AIResponseGenerator:
    """使用通义千问大模型根据岗位要求生成面试问题。"""

    @retry(retries=2, delay=1.0)
    def generate_question(self, position: str = "软件开发工程师") -> str:
        """调用通义千问大模型生成个性化面试问题"""
        print(f"正在调用通义千问生成 [{position}] 岗位的面试问题...")

        system_prompt = "你是一位资深的 HR 面试官。请根据用户提供的岗位名称，设计 1 个极具针对性的面试问题。"
        user_prompt = f"请为【{position}】岗位生成 1 个行为或技术面试问题，直接输出问题内容本身。"

        try:
            res = llm.invoke([
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt)
            ])
            return res.content.strip()
        except Exception as e:
            raise APIError(f"大模型生成问题失败: {e}")


class CandidateEvaluator:
    """候选人评估类，支持异步（asyncio）执行。"""

    async def evaluate(self, candidate_data: Dict[str, float]) -> Dict[str, Any]:
        """异步评估候选人数据并生成报告"""
        await asyncio.sleep(1)  # 模拟异步 IO / 大模型流式评估耗时
        if not candidate_data:
            return {"score": 0, "recommendation": "数据缺失"}

        score = sum(candidate_data.values()) / len(candidate_data)
        recommendation = "推荐录用 (Recommended)" if score >= 75 else "不推荐 (Not Recommended)"
        return {"score": round(score, 2), "recommendation": recommendation}


def log_execution(func):
    """记录函数执行时间的性能监控装饰器"""

    @wraps(func)
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        end = time.time()
        print(f"\n[{func.__name__}] 运行完成，总耗时: {end - start:.2f} 秒。")
        return result

    return wrapper


@log_execution
def main():
    """系统主入口：安排面试、生成问题并评估候选人。"""
    print("=== 1. 多线程面试排程 ===")
    scheduler = InterviewScheduler()
    candidates = {
        "Alice": "2026-11-15 10:00",
        "Bob": "2026-11-15 11:00"
    }
    scheduler.async_schedule(candidates)
    print(f"查询 Alice 的排程: {scheduler.get_schedule('Alice')}")

    print("\n=== 2. AI 智能问题生成 ===")
    generator = AIResponseGenerator()
    try:
        question = generator.generate_question("高级 Python 开发工程师")
        print(f"通义千问生成的面试题: {question}")
    except Exception as e:
        print(f"生成问题失败: {e}")

    print("\n=== 3. 异步候选人评估 ===")
    evaluator = CandidateEvaluator()
    candidate_data = {"communication": 85, "problem_solving": 90, "leadership": 78}
    result = asyncio.run(evaluator.evaluate(candidate_data))
    print(f"评估结果: {result}")


if __name__ == "__main__":
    main()
