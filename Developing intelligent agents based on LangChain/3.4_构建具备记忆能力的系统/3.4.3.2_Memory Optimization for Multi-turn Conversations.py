import os
import asyncio
from typing import Dict, List
from dotenv import load_dotenv

from langchain_community.chat_models import ChatTongyi
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.messages import BaseMessage, SystemMessage, trim_messages
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.output_parsers import StrOutputParser

# 1. 加载环境变量
load_dotenv()

LLM_MODEL_ID = os.getenv("LLM_MODEL_ID", "qwen-max")
LLM_API_KEY = os.getenv("LLM_API_KEY")

# 2. 初始化两个模型实例：
# - chat_llm: 负责主对话回复
# - summary_llm: 低温度负责稳定压缩历史摘要，降低成本与幻觉
chat_llm = ChatTongyi(
    model=LLM_MODEL_ID,
    dashscope_api_key=LLM_API_KEY,
    temperature=0.7,
)

summary_llm = ChatTongyi(
    model=LLM_MODEL_ID,
    dashscope_api_key=LLM_API_KEY,
    temperature=0.1,
)

# 3. 会话存储结构：按 session_id 隔离原始消息与已生成的滚动摘要
# 生产环境可将 session_histories 替换为 Redis/Postgres 持久化存储，summaries 存入对应会话元数据表
session_histories: Dict[str, ChatMessageHistory] = {}
session_summaries: Dict[str, str] = {}

# 记忆优化参数（按客服场景调优）
KEEP_RECENT_MESSAGES = 4   # 每次送入模型时，保留最近 4 条消息（约 2 轮）的原文
SUMMARY_TRIGGER_COUNT = 8  # 当原始历史消息达到 8 条时，触发一次滚动摘要压缩
MAX_CONTEXT_TOKENS = 2000  # 最终送入 Prompt 的 history 最大 Token 预算兜底


def get_session_history(session_id: str) -> BaseChatMessageHistory:
    """获取或创建指定 session_id 的原始消息历史"""
    if session_id not in session_histories:
        session_histories[session_id] = ChatMessageHistory()
    return session_histories[session_id]


def estimate_tokens(messages: List[BaseMessage]) -> int:
    """
    轻量 Token 估算器：中文约 1.5~2 字符/Token，英文约 4 字符/Token。
    若追求精确计数，可替换为模型官方 tokenizer 或 llm.get_num_tokens_from_messages(messages)。
    """
    total_chars = sum(len(m.content) if isinstance(m.content, str) else len(str(m.content)) for m in messages)
    return max(1, total_chars // 2)


async def update_rolling_summary(session_id: str) -> None:
    """
    滚动摘要核心逻辑：
    当原始消息超过阈值时，将“更早的历史消息”与“已有摘要”合并为新摘要，
    随后裁剪原始历史中已归入摘要的旧消息，仅保留最近 KEEP_RECENT_MESSAGES 条原文。
    """
    history = get_session_history(session_id)
    msgs = history.messages

    if len(msgs) <= SUMMARY_TRIGGER_COUNT:
        return

    # 拆分为“待归档旧消息”与“保留的最近原文”
    messages_to_summarize = msgs[:-KEEP_RECENT_MESSAGES]
    recent_messages = msgs[-KEEP_RECENT_MESSAGES:]
    existing_summary = session_summaries.get(session_id, "")

    formatted_dialogue = "\n".join(
        f"{'用户' if m.type == 'human' else '助手'}: {m.content}"
        for m in messages_to_summarize
    )

    summary_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "你是严谨的对话记忆压缩器。请将【已有摘要】与【新增历史对话】合并为一份精简的事实摘要。\n"
            "要求：\n"
            "1. 必须完整保留用户姓名、联系方式、订单号、编号、时间节点、偏好与已确认结论；\n"
            "2. 若后续对话修正了 earlier 信息（如改时间、改地址、换订单），以最新信息为准并覆盖旧值；\n"
            "3. 去除寒暄与冗余客套，控制在 250 字以内。"
        ),
        (
            "human",
            "【已有摘要】\n{existing_summary}\n\n"
            "【新增历史对话】\n{dialogue}\n\n"
            "请输出更新后的摘要："
        ),
    ])

    summary_chain = summary_prompt | summary_llm | StrOutputParser()
    new_summary = await summary_chain.ainvoke({
        "existing_summary": existing_summary or "无",
        "dialogue": formatted_dialogue,
    })

    # 更新摘要，并将原始历史收缩为“最近保留的原文”，避免同一批旧消息被反复摘要
    session_summaries[session_id] = new_summary.strip()
    history.messages = recent_messages


def build_optimized_history(payload: dict) -> List[BaseMessage]:
    """
    构造最终注入 Prompt 的 history 消息列表：
    1. 若存在历史摘要，将其作为上下文摘要系统提示前置；
    2. 拼接当前原始历史消息；
    3. 使用 trim_messages 做最终 Token 预算兜底，防止单条超长消息撑爆上下文。
    """
    session_id: str = payload["session_id"]
    raw_history: List[BaseMessage] = payload["history"]
    summary = session_summaries.get(session_id, "")

    combined: List[BaseMessage] = []
    if summary:
        combined.append(SystemMessage(content=f"【早期对话记忆摘要】\n{summary}"))
    combined.extend(raw_history)

    trimmed = trim_messages(
        combined,
        max_tokens=MAX_CONTEXT_TOKENS,
        strategy="last",
        token_counter=estimate_tokens,
        include_system=True,
        allow_partial=False,
    )
    return trimmed


# 4. 构建 Prompt 与 LCEL 链
prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "你是一位高效、专业的智能客服助手。请严格结合【早期对话记忆摘要】与近期对话上下文回答用户问题；"
        "若涉及其他用户未提供的数据，请明确提示，不要张冠李戴。"
    ),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{input}"),
])

# 5. 使用 RunnableWithMessageHistory 自动追加本轮 human / ai 消息到 raw_history
base_chain = (
    RunnablePassthrough.assign(
        history=RunnableLambda(build_optimized_history)
    )
    | prompt
    | chat_llm
    | StrOutputParser()
)

conversation_with_history = RunnableWithMessageHistory(
    base_chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="history",
)


# 6. 对外暴露的多用户对话服务函数
async def chat_with_user(user_id: str, message: str) -> str:
    """
    按 user_id 隔离会话：
    1. 执行当前轮对话（自动读取摘要 + 修剪后历史，并把本轮问答写入历史）；
    2. 检查是否达到滚动摘要阈值，达标则压缩旧消息并更新摘要。
    """
    config = {"configurable": {"session_id": user_id}}

    # 注意：RunnableWithMessageHistory 内部会透传 config，这里显式在入参中附带 session_id 供 build_optimized_history 读取摘要
    response = await conversation_with_history.ainvoke(
        {"input": message, "session_id": user_id},
        config=config,
    )

    await update_rolling_summary(user_id)
    return response


# 7. 测试验证：多轮对话记忆压缩 + 多用户隔离 + 关键槽位保留
async def main():
    print("🚀 开始测试带滚动摘要与 Token 兜底的多用户对话服务...\n")

    user_123_turns = [
        "你好，我是 Alice，我的订单号是 ORD-9988。",
        "我买的是机械键盘，想确认一下发货地址是不是北京市海淀区中关村大街 1 号。",
        "对了，发票抬头写“爱丽丝科技有限公司”，税号是 91110108MA01XXXX。",
        "刚才说的发货地址帮我改成上海市浦东新区世纪大道 100 号吧。",
        "顺便问一下，退换货一般需要几个工作日？",
    ]

    print("=== [用户 user_123 多轮对话（将触发摘要压缩）] ===")
    for idx, q in enumerate(user_123_turns, start=1):
        ans = await chat_with_user("user_123", q)
        print(f"第 {idx} 轮 User_123: {q}")
        print(f"第 {idx} 轮 AI: {ans}\n")

    print("--- 当前 user_123 记忆状态检查 ---")
    print("滚动摘要内容:\n", session_summaries.get("user_123", "尚未触发摘要"))
    print("保留的原始消息条数:", len(session_histories["user_123"].messages), "\n")

    print("=== [用户 user_456 隔离验证] ===")
    res_456 = await chat_with_user("user_456", "查询订单状态。")
    print("User_456: 查询订单状态。")
    print(f"AI: {res_456}\n")

    print("=== [用户 user_123 跨多轮后回忆早期关键信息] ===")
    recall_q = "请帮我汇总一下我的名字、最新订单号、最新收货地址和发票抬头。"
    recall_ans = await chat_with_user("user_123", recall_q)
    print(f"User_123: {recall_q}")
    print(f"AI: {recall_ans}\n")


if __name__ == "__main__":
    asyncio.run(main())