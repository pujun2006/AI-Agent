import os
import asyncio
from typing import List, Dict, Any
from collections import defaultdict
from functools import lru_cache
from dotenv import load_dotenv

import jieba
import langchain
from langchain_community.cache import InMemoryCache
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_core.documents import Document

# 1. 环境准备与开启 LangChain 全局 LLM 缓存
load_dotenv()
langchain.llm_cache = InMemoryCache()  # LLM 生成结果全局缓存

# 2. 初始化通义千问向量模型
embedding_model = DashScopeEmbeddings(
    model=os.getenv("EMBEDDING_MODEL_ID", "text-embedding-v2"),
    dashscope_api_key=os.getenv("LLM_API_KEY")
)

INDEX_PATH = "faiss_hybrid_index_store"


# ==========================================
# 模块一：自定义中文倒排索引引擎 (Inverted Index)
# ==========================================
class ChineseInvertedIndex:
    """基于结巴分词的精准关键词倒排索引系统"""

    def __init__(self):
        self.index = defaultdict(set)  # 使用 set 避免重复存入同一个 doc_id
        self.documents_store: Dict[int, Document] = {}

    def build_index(self, docs: List[Document]):
        """分词并构建倒排索引字典"""
        for doc_id, doc in enumerate(docs):
            self.documents_store[doc_id] = doc
            # 使用 jieba 精确分词
            words = jieba.lcut(doc.page_content)
            for word in words:
                word_clean = word.strip()
                if word_clean:  # 忽略空字符
                    self.index[word_clean].add(doc_id)

    def search(self, query: str) -> List[Document]:
        """根据查询词切词，在倒排索引中做精准关键词匹配"""
        query_words = jieba.lcut(query)
        matched_doc_ids = set()

        for word in query_words:
            if word in self.index:
                matched_doc_ids.update(self.index[word])

        return [self.documents_store[doc_id] for doc_id in matched_doc_ids]


# 全局初始化倒排索引引擎
kw_inverted_index = ChineseInvertedIndex()


# ==========================================
# 模块二：向量数据库管理 (FAISS Dense Vector)
# ==========================================
def init_or_load_vector_store() -> FAISS:
    """初始化全新的 FAISS 实例或从本地加载已有索引"""
    if os.path.exists(INDEX_PATH):
        print(f"📂 [FAISS] 从本地安全载入向量库: {INDEX_PATH}")
        return FAISS.load_local(
            folder_path=INDEX_PATH,
            embeddings=embedding_model,
            allow_dangerous_deserialization=True
        )
    else:
        print("🆕 [FAISS] 本地索引不存在，创建全新 FAISS 向量库...")
        init_doc = [Document(page_content="系统初始化节点", metadata={"category": "system"})]
        db = FAISS.from_documents(init_doc, embedding_model)
        db.save_local(INDEX_PATH)
        return db


vector_store = init_or_load_vector_store()


# ==========================================
# 模块三：数据添加与持久化 (同时更新向量库与倒排索引)
# ==========================================
def add_documents_to_system(texts: List[str], metadatas: List[Dict[str, Any]]):
    """同时更新 FAISS 向量索引与倒排关键词索引"""
    global vector_store
    docs = [Document(page_content=text, metadata=meta) for text, meta in zip(texts, metadatas)]

    # 1. 写入并持久化 FAISS 向量库
    vector_store.add_documents(docs)
    vector_store.save_local(INDEX_PATH)

    # 2. 写入倒排索引引擎
    kw_inverted_index.build_index(docs)
    print(f"✅ [索引写入成功] 成功更新 {len(docs)} 条数据至向量库与倒排索引库。")


# ==========================================
# 模块四：高效率带缓存的混合检索机制 (Cache + Hybrid Search)
# ==========================================
# 使用 lru_cache 装饰器实现业务层查询结果的高效内存缓存 (替代被误用的 ConversationBufferMemory)
@lru_cache(maxsize=128)
def search_hybrid_with_cache(query: str, k: int = 3) -> List[tuple]:
    """
    带 LRU 内存缓存的混合检索函数：
    优先检查内存缓存 -> 缓存未命中则融合倒排索引（关键词匹配）与向量检索（语义相似度）
    """
    print(f"\n🔍 [缓存未命中 - 触发实际检索] 正在检索: '{query}'...")

    # 1. 倒排索引检索 (关键词精准匹配)
    keyword_results = kw_inverted_index.search(query)

    # 2. FAISS 向量检索 (语义相似度求近邻)
    vector_results = vector_store.similarity_search(query, k=k)

    # 3. 结果去重与融合（Hybrid Deduplication）
    combined_docs = []
    seen_contents = set()

    # 优先并入关键词精准匹配到的结果
    for doc in keyword_results:
        if doc.page_content not in seen_contents and doc.metadata.get("category") != "system":
            combined_docs.append((doc, "倒排索引匹配"))
            seen_contents.add(doc.page_content)

    # 再补全语义相似度匹配的结果
    for doc in vector_results:
        if doc.page_content not in seen_contents and doc.metadata.get("category") != "system":
            combined_docs.append((doc, "FAISS向量匹配"))
            seen_contents.add(doc.page_content)

    # 缓存装饰器需要返回可哈希的 tuple 集合
    return tuple(combined_docs[:k])


# 包装暴露给调用的查询接口
def query_with_cache(query: str, k: int = 3):
    """带缓存命中判断的检索接口"""
    # 检查 lru_cache 的命中状态
    cache_info_before = search_hybrid_with_cache.cache_info()

    # 执行查询
    results = search_hybrid_with_cache(query, k=k)

    cache_info_after = search_hybrid_with_cache.cache_info()
    if cache_info_after.hits > cache_info_before.hits:
        print(f"⚡ [内存缓存命中] 成功从 lru_cache 中快速获取结果，无需再次调用向量库或词频引擎！")

    return results


# ==========================================
# 5. 运行测试与验证
# ==========================================
if __name__ == "__main__":
    print("--- 1. 初始化并写入订单数据 ---")
    raw_texts = [
        "订单已发货，物流单号为 SF10023490。",
        "订单已取消，退款金额已原路退回。",
        "订单处理中，正在等待仓储拣货打包。"
    ]
    raw_metadatas = [
        {"order_id": "ORD-01", "status": "Shipped"},
        {"order_id": "ORD-02", "status": "Canceled"},
        {"order_id": "ORD-03", "status": "Processing"}
    ]

    add_documents_to_system(raw_texts, raw_metadatas)

    print("\n--- 2. 第一次查询：触发倒排索引 + 向量库联合检索 ---")
    results_1 = query_with_cache("查询订单状态")
    for doc, source in results_1:
        print(f"  • [{source}] -> {doc.page_content} (元数据: {doc.metadata})")

    print("\n--- 3. 第二次完全相同的查询：触发内存缓存命中 ---")
    results_2 = query_with_cache("查询订单状态")
    for doc, source in results_2:
        print(f"  • [{source}] -> {doc.page_content}")

    print("\n--- 4. 再次查询其他关键词 ---")
    results_3 = query_with_cache("取消退款")
    for doc, source in results_3:
        print(f"  • [{source}] -> {doc.page_content}")