import os
import asyncio
from typing import Dict
from dotenv import load_dotenv

from langchain_community.chat_models import ChatTongyi
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.output_parsers import StrOutputParser

# 1. 加载环境变量
load_dotenv()

# 2. 初始化通义千问大模型
llm = ChatTongyi(
    model=os.getenv("LLM_MODEL_ID", "qwen-max"),
    dashscope_api_key=os.getenv("LLM_API_KEY"),
    temperature=0.7
)

# 3. 内存存储：用于按 session_id 隔离不同用户的对话历史
# (生产环境中建议替换为 RedisChatMessageHistory 或 PostgresChatMessageHistory)
user_store: Dict[str, ChatMessageHistory] = {}

def get_session_history(session_id: str) -> BaseChatMessageHistory:
    """根据用户/会话 ID 获取或创建对应的对话历史句柄"""
    if session_id not in user_store:
        user_store[session_id] = ChatMessageHistory()
    return user_store[session_id]

# 4. 构建带 System 提示词和对话历史占位符的 Prompt 模板
prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一位高效、专业的智能客服助手。请根据对话上下文和用户的需求提供有帮助的解答。"),
    MessagesPlaceholder(variable_name="history"),  # 动态注入历史上下文
    ("human", "{input}")
])

# 5. 构建基本的 LCEL 处理链
base_chain = prompt | llm | StrOutputParser()

# 6. 使用 RunnableWithMessageHistory 包装基础链，自动管理历史会话
conversation_with_history = RunnableWithMessageHistory(
    base_chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="history"
)

# 7. 对外暴露的多用户对话统一服务函数（支持异步）
async def chat_with_user(user_id: str, message: str) -> str:
    """按 user_id 路由到专属对话上下文并进行交流"""
    config = {"configurable": {"session_id": user_id}}
    response = await conversation_with_history.ainvoke(
        {"input": message},
        config=config
    )
    return response

# 8. 测试验证：多用户会话隔离
async def main():
    print("🚀 开始测试通义千问多用户隔离对话服务...\n")

    # --- 用户 1 (user_123) 的对话场景 ---
    print("=== [用户 user_123] ===")
    res1 = await chat_with_user("user_123", "你好，我是 Alice，我的订单号是 ORD-9988。")
    print(f"User_123: 你好，我是 Alice，我的订单号是 ORD-9988。")
    print(f"AI: {res1}\n")

    # --- 用户 2 (user_456) 的对话场景 ---
    print("=== [用户 user_456] ===")
    res2 = await chat_with_user("user_456", "查询订单状态。")
    print(f"User_456: 查询订单状态。")
    print(f"AI: {res2}\n")  # AI 不会混淆 user_123 的订单信息

    # --- 回到用户 1 (user_123) 验证历史上下文继承 ---
    print("=== [用户 user_123 上下文追问] ===")
    res3 = await chat_with_user("user_123", "请问我刚才说的订单号是多少？我的名字是？")
    print(f"User_123: 请问我刚才说的订单号是多少？我的名字是？")
    print(f"AI: {res3}\n")

if __name__ == "__main__":
    asyncio.run(main())