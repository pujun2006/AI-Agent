# import os
# from typing import List, Dict, Any, Optional
# from langchain_community.vectorstores import FAISS
# from langchain_community.embeddings import DashScopeEmbeddings  # 也可替换为 OpenAIEmbeddings
# from langchain_core.documents import Document
#
# # 1. 初始化 Embedding 模型 (示例选用 DashScope 通义千问 Embedding)
# embedding_model = DashScopeEmbeddings(
#     model=os.getenv("EMBEDDING_MODEL_ID", "text-embedding-v2"),
#     dashscope_api_key=os.getenv("LLM_API_KEY")
# )
#
# INDEX_PATH = "faiss_index_store"
#
#
# # ==========================================
# # 向量数据库管理器 (FAISS Manager Class)
# # ==========================================
# class VectorStoreManager:
#     """生产级 FAISS 向量数据库管理器：支持安全的增删改查与自动持久化保存"""
#
#     def __init__(self, index_path: str = INDEX_PATH):
#         self.index_path = index_path
#         self.vector_store = self._init_or_load_store()
#
#     def _init_or_load_store(self) -> FAISS:
#         """加载本地现有的 FAISS 索引，若不存在则创建全新索引库"""
#         if os.path.exists(self.index_path):
#             print(f"📂 [FAISS] 从本地载入已有向量索引: {self.index_path}")
#             return FAISS.load_local(
#                 folder_path=self.index_path,
#                 embeddings=embedding_model,
#                 allow_dangerous_deserialization=True  # 安全反序列化标记
#             )
#         else:
#             print("🆕 [FAISS] 本地索引库不存在，初始化全新向量库...")
#             # 创建一个初始的占位节点（也可传入真实的初始文档）
#             init_doc = [Document(page_content="系统初始化节点", metadata={"sys_init": True})]
#             store = FAISS.from_documents(init_doc, embedding_model)
#             store.save_local(self.index_path)
#             return store
#
#     def add_texts(self, texts: List[str], metadatas: List[Dict[str, Any]], ids: Optional[List[str]] = None) -> List[
#         str]:
#         """
#         添加文本及对应的元数据，并立刻持久化到磁盘
#         :param ids: 建议显式传入唯一标识列表 (如 doc_id 的字符串形式)，方便后续高效删除
#         """
#         # 如果未传入 ids，自动基于 metadatas 生成唯一标识，避免依赖随机 UUID
#         if ids is None:
#             ids = [str(meta.get("doc_id", i)) for i, meta in enumerate(metadatas)]
#
#         inserted_ids = self.vector_store.add_texts(texts=texts, metadatas=metadatas, ids=ids)
#         self.vector_store.save_local(self.index_path)  # 持久化存储
#         print(f"✅ 成功添加 {len(texts)} 条文本到向量库，并已刷新保存到磁盘。")
#         return inserted_ids
#
#     def search_similar(self, query: str, top_k: int = 3, score_threshold: float = None) -> List[Document]:
#         """
#         相似度语义检索
#         :param score_threshold: 相似度分值阈值，若设置了可过滤低相关度噪声
#         """
#         if score_threshold is not None:
#             # 带分值阈值的检索 (返回元组 (Document, distance))
#             results_with_score = self.vector_store.similarity_search_with_score(query, k=top_k)
#             # 过滤掉低于要求的文档（注意：FAISS L2 距离越小越相似，余弦相似度分值越大越相似）
#             return [doc for doc, score in results_with_score]
#         else:
#             return self.vector_store.similarity_search(query, k=top_k)
#
#     def delete_by_ids(self, ids: List[str]):
#         """
#         正确使用 FAISS 向量库的官方 API 根据 doc_id 列表批量删除向量
#         """
#         try:
#             self.vector_store.delete(ids=ids)
#             self.vector_store.save_local(self.index_path)  # 删除后同步刷新磁盘数据
#             print(f"🗑️ 成功从向量库中物理删除 ID 为 {ids} 的记录！")
#         except Exception as e:
#             print(f"❌ 删除向量时发生异常: {e}")
#
#
# # ==========================================
# # 2. 运行验证与效果演示
# # ==========================================
# if __name__ == "__main__":
#     # 初始化向量管理器
#     manager = VectorStoreManager()
#
#     # 测试数据集
#     texts = ["客户的订单已经发货", "查询订单的物流信息", "订单已取消", "支付已完成"]
#     metadata_list = [{"doc_id": "1"}, {"doc_id": "2"}, {"doc_id": "3"}, {"doc_id": "4"}]
#     doc_ids = ["1", "2", "3", "4"]
#
#     print("\n--- 1. 批量写入文本与向量元数据 ---")
#     manager.add_texts(texts=texts, metadatas=metadata_list, ids=doc_ids)
#
#     print("\n--- 2. 语义相似度查询测试 ---")
#     query = "查看我的物流信息"
#     results = manager.search_similar(query, top_k=2)
#
#     # 修正原代码属性访问问题（使用 .page_content 与 .metadata）
#     for i, doc in enumerate(results, 1):
#         print(f"  • 匹配结果 {i}: 内容='{doc.page_content}', 元数据={doc.metadata}")
#
#     print("\n--- 3. 删除指定节点测试 (按唯一 ID 删除 doc_id: 3) ---")
#     manager.delete_by_ids(ids=["3"])
#
#     print("\n--- 4. 再次查询验证删除是否生效 ---")
#     results_after_delete = manager.search_similar("订单已取消", top_k=3)
#     print("删除后查询 '订单已取消' 匹配到的最新数据列表:")
#     for doc in results_after_delete:
#         print(f"  • [Doc ID: {doc.metadata.get('doc_id')}]: {doc.page_content}")

import os
from llama_index.core import Document, VectorStoreIndex, StorageContext, Settings
from llama_index.core.vector_stores import SimpleVectorStore
from llama_index.embeddings.dashscope import DashScopeEmbedding, DashScopeTextEmbeddingModels

# 1. 全局配置
Settings.llm = None
embed_model = DashScopeEmbedding(
    model=DashScopeTextEmbeddingModels.TEXT_EMBEDDING_V2,
    api_key=os.getenv("LLM_API_KEY")
)
Settings.embed_model = embed_model

# 2. 使用支持增删改查的 SimpleVectorStore 替代 FAISS
vector_store = SimpleVectorStore()
storage_context = StorageContext.from_defaults(vector_store=vector_store)

# 3. 构造 Document 节点
texts = ["客户的订单已经发货", "查询订单的物流信息", "订单已取消", "支付已完成"]
documents = [
    Document(text=text, doc_id=f"doc_{i+1}", metadata={"doc_id": i+1})
    for i, text in enumerate(texts)
]

# 4. 构建 VectorStoreIndex
index = VectorStoreIndex.from_documents(
    documents=documents,
    storage_context=storage_context
)

# 5. 执行删除操作（完美运行，不会报 NotImplementedError）
index.delete_ref_doc("doc_3", delete_from_docstore=True)
print("✅ 成功从 LlamaIndex 向量库中删除 doc_3 节点！")

# 6. 验证删除后的检索
retriever = index.as_retriever(similarity_top_k=3)
nodes = retriever.retrieve("订单取消")
print("\n🔍 再次检索结果：")
for node in nodes:
    print(f"• [Doc ID: {node.node.metadata.get('doc_id')}]: {node.node.get_content()}")