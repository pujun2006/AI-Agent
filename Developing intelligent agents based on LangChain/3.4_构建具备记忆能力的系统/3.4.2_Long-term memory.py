import os
import uuid
from dataclasses import dataclass
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import ToolRuntime, tool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

load_dotenv()


@dataclass
class UserContext:
    user_id: str


# 1. 初始化长期记忆 Store（生产环境可替换为 PostgresStore）
store = InMemoryStore()

# 2. 初始化短期记忆 Checkpointer（管理单条 thread_id 内的消息历史）
checkpointer = InMemorySaver()


@tool
def save_user_memory(fact: str, category: str, runtime: ToolRuntime[UserContext]) -> str:
    """将用户的长期偏好、身份属性或重要事实保存到跨会话长期记忆中。"""
    user_id = runtime.context.user_id
    namespace = (user_id, "memories")
    memory_id = str(uuid.uuid4())
    runtime.store.put(
        namespace,
        memory_id,
        {"fact": fact, "category": category},
    )
    return f"已记录长期记忆（分类：{category}）：{fact}"


@tool
def recall_user_memories(runtime: ToolRuntime[UserContext]) -> str:
    """读取当前用户在历史会话中保存的所有长期记忆。"""
    user_id = runtime.context.user_id
    namespace = (user_id, "memories")
    items = runtime.store.search(namespace, limit=20)
    if not items:
        return "当前暂无已保存的长期记忆。"
    records = [f"- [{item.value.get('category')}] {item.value.get('fact')}" for item in items]
    return "\n".join(records)


def build_memory_agent():
    api_key = (os.getenv("LLM_API_KEY") or os.getenv("DASHSCOPE_API_KEY") or "").strip()
    if not api_key:
        raise ValueError("请先在环境变量或 .env 中设置 LLM_API_KEY。")

    llm = ChatOpenAI(
        model="qwen-plus",
        api_key=api_key,
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        temperature=0,
    )

    system_prompt = (
        "你是一个具备长期记忆能力的智能助手。\n"
        "1. 当用户明确表达个人偏好、职业背景或长期约束时，调用 save_user_memory 保存。\n"
        "2. 当需要结合用户过往偏好或回答涉及历史偏好的问题时，先调用 recall_user_memories 查询。\n"
        "3. 回答应简洁、自然，不要生硬复述内部存储结构。"
    )

    return create_agent(
        model=llm,
        tools=[save_user_memory, recall_user_memories],
        system_prompt=system_prompt,
        store=store,
        checkpointer=checkpointer,
        context_schema=UserContext,
    )


def main():
    agent = build_memory_agent()

    # 会话 1（thread-101）：写入长期记忆
    print("=== 会话 1（thread-101） ===")
    res1 = agent.invoke(
        {"messages": [{"role": "user", "content": "记住：我是后端工程师，平时主要用 Python，不喜欢冗长的解释。"}]},
        config={"configurable": {"thread_id": "thread-101"}},
        context=UserContext(user_id="user_001"),
    )
    print("AI:", res1["messages"][-1].content)

    # 会话 2（thread-202）：切换全新线程，验证同一 user_001 的跨线程记忆召回
    print("\n=== 会话 2（thread-202，全新会话线程） ===")
    res2 = agent.invoke(
        {"messages": [{"role": "user", "content": "给我推荐一个适合我的任务队列方案，直接给结论。"}]},
        config={"configurable": {"thread_id": "thread-202"}},
        context=UserContext(user_id="user_001"),
    )
    print("AI:", res2["messages"][-1].content)

    # 查询指定用户的长期记忆
    items = store.search(("user_001", "memories"))

    print("\n=== 长期记忆（InMemoryStore）内容 ===")
    if not items:
        print("暂无长期记忆")
    else:
        for item in items:
            print(f"Key: {item.key}")
            print(f"Value: {item.value}")
            print(f"创建时间: {item.created_at} | 更新时间: {item.updated_at}\n")

    print("\n=== 短期记忆（thread-101）消息历史 ===")
    state_101 = agent.get_state({"configurable": {"thread_id": "thread-101"}})
    for msg in state_101.values.get("messages", []):
        # msg.type 可能是 'human'、'ai' 或 'tool'
        print(f"[{msg.type}] {msg.content}")
        # 如果是发起工具调用的 AI 消息，还可以打印调用的工具名与参数
        if getattr(msg, "tool_calls", None):
            print(f"   -> 工具调用: {msg.tool_calls}")

if __name__ == "__main__":
    main()