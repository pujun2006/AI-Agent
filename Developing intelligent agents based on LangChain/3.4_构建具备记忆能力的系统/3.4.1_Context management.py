import os
import asyncio
from typing import Dict
from dotenv import load_dotenv

from langchain_community.chat_models import ChatTongyi
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.runnables import RunnablePassthrough
from langchain_core.messages import trim_messages
from langchain_core.output_parsers import StrOutputParser

# 1. 加载环境变量
load_dotenv()

# 2. 初始化通义千问大模型
llm = ChatTongyi(
    model=os.getenv("LLM_MODEL_ID", "qwen-max"),
    dashscope_api_key=os.getenv("LLM_API_KEY"),
    temperature=0.7
)

# 3. 内存存储：存储各 Session 的完整对话历史
session_store: Dict[str, ChatMessageHistory] = {}

def get_session_history(session_id: str) -> BaseChatMessageHistory:
    if session_id not in session_store:
        session_store[session_id] = ChatMessageHistory()
    return session_store[session_id]

# 4. 配置消息裁剪器 (取代原先的 max_length=5 限制)
# 此处配置为只保留最近的 5 条消息 (token_counter 可以用 len，也可以指定 LLM)
message_trimmer = trim_messages(
    max_tokens=5,
    strategy="last",          # 只保留最新的消息
    token_counter=len,        # 简单按消息条数计数 (也可传 llm 计算真实 token)
    include_system=True,      # 确保系统提示词永远保留
    allow_partial=False,
    start_on="human"          # 确保截断后第一条上下文是 Human 消息
)

# 5. 构建带有上下文占位符的 Prompt 模板
prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一位专业的客服助手。请基于上下文友好地回答用户问题。"),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{input}")
])

# 6. 使用 LCEL 构建包含“消息裁剪”的处理链
# RunnablePassthrough.assign 负责在传入 Prompt 之前先把 chat_history 进行裁剪
chain = (
    RunnablePassthrough.assign(
        chat_history=lambda x: message_trimmer.invoke(x["chat_history"])
    )
    | prompt
    | llm
    | StrOutputParser()
)

# 7. 绑定带 Session 历史记录的管理句柄
conversation_with_memory = RunnableWithMessageHistory(
    chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="chat_history"
)

# 8. 测试验证：滑动窗口截断机制
async def main():
    session_id = "user_session_001"
    config = {"configurable": {"session_id": session_id}}

    print("🚀 开始模拟多轮对话，测试上下文限制逻辑...\n")

    # 模拟连续发送 6 轮对话（超过 max_length=5 的限制）
    dialogues = [
        "你好，我是张三，我的客户编号是 C1001。",
        "我想了解一下理财产品。",
        "我的风险偏好是稳健型。",
        "推荐一个年化收益 4% 左右的产品。",
        "这个产品的封闭期是多久？",
        "请问你还记得我的名字和客户编号吗？"  # 第6轮：早期消息已被滑动窗口裁掉
    ]

    for i, user_msg in enumerate(dialogues, 1):
        print(f"--- [第 {i} 轮对话] ---")
        print(f"User: {user_msg}")
        response = await conversation_with_memory.ainvoke(
            {"input": user_msg},
            config=config
        )
        print(f"AI: {response}\n")

    # 验证实际保留在 Prompt 中的最后 5 条消息
    raw_history = get_session_history(session_id).messages
    print("=" * 50)
    print(f"📊 数据库中实际记录了 {len(raw_history)} 条消息，但发送给千问时被裁剪为最新的 5 条。")

if __name__ == "__main__":
    asyncio.run(main())