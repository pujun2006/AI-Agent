import os
import asyncio
from typing import List, Optional
from dotenv import load_dotenv

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_core.documents import Document

# 1. 加载环境变量
load_dotenv()

# 2. 初始化通义千问 Embedding 模型 (默认使用 text-embedding-v2/v3)
embeddings = DashScopeEmbeddings(
    model=os.getenv("EMBEDDING_MODEL_ID", "text-embedding-v2"),
    dashscope_api_key=os.getenv("LLM_API_KEY")
)

INDEX_PATH = "faiss_user_preferences_index"


# 3. 初始化或加载向量数据库
def init_or_load_vector_store() -> FAISS:
    """初始化全新的 FAISS 实例或从本地加载已有的索引"""
    if os.path.exists(INDEX_PATH):
        print(f"📂 发现已有索引，正在从本地加载：{INDEX_PATH}")
        # FAISS 反序列化本地 pickle 文件时需要显式开启允许开关
        return FAISS.load_local(
            folder_path=INDEX_PATH,
            embeddings=embeddings,
            allow_dangerous_deserialization=True
        )
    else:
        print("🆕 本地未找到索引，正在创建新的 FAISS 向量存储...")
        # 使用初始化占位文档创建空的 FAISS 容器
        init_doc = [Document(page_content="系统初始化根文本", metadata={"user_id": "system"})]
        vector_store = FAISS.from_documents(init_doc, embeddings)
        vector_store.save_local(INDEX_PATH)
        return vector_store


# 实例化向量存储对象
vector_store = init_or_load_vector_store()


# 4. 存储用户偏好数据
def store_user_preference(user_id: str, preference: str):
    """添加用户偏好文本，并写入精确的 user_id 元数据标号"""
    global vector_store

    # 构建带精准元数据的 Document
    doc = Document(
        page_content=preference,
        metadata={"user_id": user_id}
    )

    # 存入向量索引
    vector_store.add_documents([doc])

    # 持久化落盘到本地
    vector_store.save_local(INDEX_PATH)
    print(f"✅ 成功存入并持久化用户 [{user_id}] 的偏好数据: '{preference}'")


# 5. 检索指定用户的偏好
def retrieve_user_preference(user_id: str, query: str = "偏好与习惯", k: int = 1) -> List[Document]:
    """使用 Metadata Filter 精确过滤指定 user_id 的向量，并在其内部进行语义相似度搜索"""
    # 使用 metadata 过滤条件，彻底避免不同用户的数据混淆
    search_filter = {"user_id": user_id}

    results = vector_store.similarity_search(
        query=query,
        k=k,
        filter=search_filter
    )
    return results


# 6. 测试与验证
if __name__ == "__main__":
    print("\n--- 1. 写入多用户偏好数据 ---")
    store_user_preference("user_123", "喜欢高风险高收益的科技股与加密货币交易，偏好短期对冲策略。")
    store_user_preference("user_123", "极度厌恶房地产信托类产品。")
    store_user_preference("user_456", "性格保守，偏好国债和大型国有银行的低风险理财产品。")

    print("\n--- 2. 精确检索用户 user_123 的投资偏好 ---")
    u123_prefs = retrieve_user_preference(user_id="user_123", query="股票与加密资产", k=2)
    for i, doc in enumerate(u123_prefs, 1):
        print(f"匹配项 {i} [User: {doc.metadata.get('user_id')}]: {doc.page_content}")

    print("\n--- 3. 验证数据隔离：检索 user_456 的偏好 ---")
    u456_prefs = retrieve_user_preference(user_id="user_456", query="投资偏好", k=1)
    for i, doc in enumerate(u456_prefs, 1):
        print(f"匹配项 {i} [User: {doc.metadata.get('user_id')}]: {doc.page_content}")