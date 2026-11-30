import os
import asyncio
from typing import List, Dict, Any
from dotenv import load_dotenv

# 1. 最新规范引用路径
from langchain_community.chat_models import ChatTongyi
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document

# 加载环境变量
load_dotenv()

# ==========================================
# 模块一：基于通义千问与 LCEL 的结构化信息提取
# ==========================================
# 初始化 LLM 模型 (推荐 qwen-max / qwen-plus)
llm = ChatTongyi(
    model=os.getenv("LLM_MODEL_ID", "qwen-max"),
    dashscope_api_key=os.getenv("LLM_API_KEY"),
    temperature=0.0
)

# 使用 ChatPromptTemplate 构建标准的 Prompt 模板
prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个高效的数据提取助手。请严格从用户描述中提取关键字段。"),
    ("human", "从以下客户订单描述中提取订单号、产品名称和数量：\n描述：{order_text}")
])

# 使用 LCEL 管道语法构建处理链 (| 操作符)
extraction_chain = prompt | llm | StrOutputParser()


async def parse_order(order_text: str) -> str:
    """异步调用 LCEL 链解析订单文本"""
    response = await extraction_chain.ainvoke({"order_text": order_text})
    return response


# ==========================================
# 模块二：基于 DashScopeEmbeddings + FAISS 的知识库管理
# ==========================================
# 初始化通义千问向量模型
embedding_model = DashScopeEmbeddings(
    model=os.getenv("EMBEDDING_MODEL_ID", "text-embedding-v2"),
    dashscope_api_key=os.getenv("LLM_API_KEY")
)

INDEX_PATH = "faiss_knowledge_base"


def init_or_load_vector_store() -> FAISS:
    """自动创建或从本地安全加载 FAISS 索引"""
    if os.path.exists(INDEX_PATH):
        print(f"📂 [FAISS] 从本地安全载入向量库: {INDEX_PATH}")
        return FAISS.load_local(
            folder_path=INDEX_PATH,
            embeddings=embedding_model,
            allow_dangerous_deserialization=True  # 明确反序列化安全许可
        )
    else:
        print("🆕 [FAISS] 本地索引不存在，创建全新知识库...")
        init_doc = [Document(page_content="系统知识库初始化节点", metadata={"doc_id": 0})]
        db = FAISS.from_documents(init_doc, embedding_model)
        db.save_local(INDEX_PATH)
        return db


vector_store = init_or_load_vector_store()


def add_to_knowledge_base(texts: List[str], metadata_list: List[Dict[str, Any]]):
    """将文本与结构化元数据存入向量库并及时持久化"""
    global vector_store

    docs = [
        Document(page_content=text, metadata=meta)
        for text, meta in zip(texts, metadata_list)
    ]

    # 写入向量库
    vector_store.add_documents(docs)

    # 持久化刷新到本地硬盘
    vector_store.save_local(INDEX_PATH)
    print(f"✅ 成功写入 {len(texts)} 条数据到知识库。")


def query_knowledge_base(query: str, top_k: int = 2) -> List[Document]:
    """相似度语义检索"""
    results: List[Document] = vector_store.similarity_search(query, k=top_k)
    return results


# ==========================================
# 3. 异步主流程运行与验证
# ==========================================
async def main():
    print("--- 1. 测试 LCEL 结构化订单文本解析 ---")
    order_text = "客户订购了2台iPhone 14，订单号为ABC123。"
    parsed_result = await parse_order(order_text)
    print(f"解析结果:\n{parsed_result}\n")

    print("--- 2. 测试知识库数据写入 ---")
    texts = ["客户的订单号是ABC123", "客户的订单已发货，物流单号为 SF10086", "客户取消了订单DEF456"]
    metadata = [{"doc_id": 1}, {"doc_id": 2}, {"doc_id": 3}]
    add_to_knowledge_base(texts, metadata)

    print("\n--- 3. 测试知识库语义查询 ---")
    query = "查询订单ABC123的状态"
    results = query_knowledge_base(query, top_k=2)

    # 修正：使用标准的属性访问 (result.page_content 与 result.metadata)
    for idx, result in enumerate(results, 1):
        print(f"[{idx}] 内容: {result.page_content} | 元数据: {result.metadata}")


if __name__ == "__main__":
    asyncio.run(main())
