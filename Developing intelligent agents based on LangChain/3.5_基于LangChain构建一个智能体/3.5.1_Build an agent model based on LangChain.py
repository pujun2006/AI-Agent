import os
import time
import asyncio
from typing import Dict, Any, Callable
from functools import wraps
from dotenv import load_dotenv

import langchain
from langchain_community.cache import InMemoryCache
from langchain_community.chat_models import ChatTongyi
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableBranch, RunnableLambda

# 1. 环境准备与开启全局响应缓存
load_dotenv()
langchain.llm_cache = InMemoryCache()


# 2. 性能监控装饰器（保留你原有的性能统计需求）
class PerformanceMonitor:
    """性能监控器：记录并报告 LCEL 链/任务的耗时"""

    def __init__(self):
        self.execution_times = []

    def log_time(self, name: str = None):
        """装饰器：异步测量指定任务或链的执行时间"""

        def decorator(func: Callable):
            task_name = name or func.__name__

            @wraps(func)
            async def wrapper(*args, **kwargs):
                start = time.perf_counter()
                result = await func(*args, **kwargs)
                elapsed = time.perf_counter() - start
                self.execution_times.append((task_name, elapsed))
                print(f"⏱️  [性能监控] 任务 '{task_name}' 耗时: {elapsed:.2f} 秒")
                return result

            return wrapper

        return decorator

    def report(self):
        """生成最终性能报告"""
        print("\n" + "=" * 20 + " 📊 性能评估报告 " + "=" * 20)
        if not self.execution_times:
            print("未记录到任何执行数据。")
            return
        total = sum(t[1] for t in self.execution_times)
        avg = total / len(self.execution_times)
        for task_name, t in self.execution_times:
            print(f" • 任务 [{task_name}]: {t:.2f}s")
        print(f"--------------------------------------------------")
        print(f" 运行任务总数 : {len(self.execution_times)}")
        print(f" 累计总耗时   : {total:.2f}s")
        print(f" 平均任务耗时 : {avg:.2f}s")
        print("=" * 52 + "\n")


# 实例化全局监控器
monitor = PerformanceMonitor()

# 3. 初始化真实通义千问模型 (Qwen)
llm = ChatTongyi(
    model=os.getenv("LLM_MODEL_ID", "qwen-max"),
    dashscope_api_key=os.getenv("LLM_API_KEY"),
    temperature=0.5
)

# 4. 构建标准 LCEL 处理链（替代手写的 TemplateTask）
# (1) 问候链
greet_prompt = PromptTemplate.from_template("你是一位礼貌的智能助手，请热情地向用户 {name_or_query} 打招呼并简单自我介绍。")
greet_chain = greet_prompt | llm | StrOutputParser()

# (2) 查询分析链
query_prompt = PromptTemplate.from_template("你是一位专业的数据与知识专家，请针对主题“{name_or_query}”给出一份简短的核心要点解读（100字以内）。")
query_chain = query_prompt | llm | StrOutputParser()

# 默认兜底链
default_prompt = PromptTemplate.from_template("回答以下通用问题：{name_or_query}")
default_chain = default_prompt | llm | StrOutputParser()

# 5. 使用 RunnableBranch 构建动态路由（替代手写的 RouterChain）
router_branch = RunnableBranch(
    (
        lambda x: x.get("type") == "greet",
        RunnableLambda(lambda x: {"name_or_query": x.get("name", "用户")}) | greet_chain
    ),
    (
        lambda x: x.get("type") == "query",
        RunnableLambda(lambda x: {"name_or_query": x.get("query", "未知主题")}) | query_chain
    ),
    RunnableLambda(lambda x: {"name_or_query": x.get("input", "")}) | default_chain
)


# 6. 主程序入口与任务打包执行
@monitor.log_time(name="Agent 主程序流程")
async def main():
    print("🚀 启动通义千问 LangChain 智能体系统...\n")

    # 定义测试用例：路由条件与输入数据
    test_inputs = [
        {"type": "greet", "name": "Alice"},
        {"type": "query", "query": "机器学习在金融风控中的应用"}
    ]

    for item in test_inputs:
        route_type = item.get("type")
        print(f"🔀 [路由分析] 收到请求，意图类型: {route_type}")

        # 使用带有性能耗时统计的方式调用动态路由链
        @monitor.log_time(name=f"路由任务-{route_type}")
        async def execute_route():
            return await router_branch.ainvoke(item)

        response = await execute_route()
        print(f"🤖 [通义千问输出]:\n{response}\n" + "-" * 50)


# 执行主流程并打印报告
if __name__ == "__main__":
    asyncio.run(main())
    monitor.report()


# 并发处理示例
import asyncio


@monitor.log_time(name="Agent 主程序流程")
async def main():
    print("🚀 启动通义千问 LangChain 智能体系统...\n")

    test_inputs = [
        {"type": "greet", "name": "Alice"},
        {"type": "query", "query": "机器学习在金融风控中的应用"}
    ]

    # 定义单条任务的异步包裹函数
    async def process_item(item):
        route_type = item.get("type")

        @monitor.log_time(name=f"路由任务-{route_type}")
        async def execute_route():
            return await router_branch.ainvoke(item)

        response = await execute_route()
        print(f"🤖 [通义千问响应 - {route_type}]:\n{response}\n" + "-" * 50)
        return response

    print("⚡ 开始并发（Parallel）执行所有测试用例...\n")

    # 核心：使用 asyncio.gather 将所有任务打包并发执行
    results = await asyncio.gather(*(process_item(item) for item in test_inputs))


if __name__ == "__main__":
    asyncio.run(main())
    monitor.report()
