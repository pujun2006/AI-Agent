import jieba
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import List, Set, Dict


# ==========================================
# 1. 单进程分词与倒排索引构建子任务 (供多进程调用)
# ==========================================
def _process_doc_chunk(chunk_data: List[tuple]) -> Dict[str, Set[int]]:
    """
    子进程执行块：对分配到的文档切片进行 jieba 分词并建立局部索引
    chunk_data 格式: [(doc_id, text), ...]
    """
    local_index = defaultdict(set)
    for doc_id, text in chunk_data:
        # 使用 jieba 进行精确中文分词
        tokens = jieba.lcut(text)
        for token in tokens:
            clean_token = token.strip()
            if clean_token:  # 过滤空字符
                local_index[clean_token].add(doc_id)
    return local_index


# ==========================================
# 2. 面向对象的通用高效倒排索引类
# ==========================================
class InvertedIndex:
    """高效中文倒排索引引擎，支持多进程并行构建与布尔逻辑检索"""

    def __init__(self):
        # 倒排字典: { 词条: {文档ID_1, 文档ID_2, ...} }
        self.index: Dict[str, Set[int]] = defaultdict(set)
        self.documents: Dict[int, str] = {}  # 存储原始文档内容

    def build_index_parallel(self, docs: List[str], chunk_size: int = 1000, max_workers: int = 4):
        """
        多进程并行构建倒排索引（适合海量文本数据）
        """
        print(f"🚀 开始构建索引，共计 {len(docs)} 条文档...")
        # 记录原始文本并生成全局 doc_id
        doc_tuples = [(doc_id, text) for doc_id, text in enumerate(docs)]
        for doc_id, text in doc_tuples:
            self.documents[doc_id] = text

        # 将数据切分为多个块 (Chunks)，并发分发给不同 CPU 核心
        chunks = [doc_tuples[i:i + chunk_size] for i in range(0, len(doc_tuples), chunk_size)]

        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            futures = [executor.submit(_process_doc_chunk, chunk) for chunk in chunks]

            # 汇总各子进程计算出的局部索引（Merge Step）
            for future in as_completed(futures):
                partial_index = future.result()
                for word, doc_ids in partial_index.items():
                    self.index[word].update(doc_ids)

        print(f"✅ 倒排索引构建完成！索引词条总量: {len(self.index)}")

    def search_term(self, query: str) -> Set[int]:
        """单词条精准查询，返回命中的文档 ID 集合"""
        return self.index.get(query, set())

    def boolean_search_and(self, queries: List[str]) -> List[Dict[str, str]]:
        """
        布尔 AND 查询（交集优化）：
        按倒排表长度从小到大排序后再做交集运算，极大地减少匹配运算次数
        """
        if not queries:
            return []

        # 获取所有词条对应的文档集合
        matched_sets = [self.search_term(query) for query in queries]

        # 只要有一个词条完全未命中，整体交集结果必然为空
        if any(len(s) == 0 for s in matched_sets):
            return []

        # 优化策略：优先对短集合求交集，提速显著
        matched_sets.sort(key=len)
        intersection_result = set.intersection(*matched_sets)

        # 格式化输出匹配到的结果文本
        return [
            {"doc_id": doc_id, "content": self.documents[doc_id]}
            for doc_id in sorted(intersection_result)
        ]


# ==========================================
# 3. 运行验证与案例演示
# ==========================================
if __name__ == "__main__":
    # 测试数据集
    documents = [
        "订单已发货，顺丰单号：SF1001",
        "订单已取消，退款处理中",
        "订单正在处理中，仓库即将发货",
        "发货状态查询：包裹已到达北京分拨中心",
        "客户申请退货退款"
    ]

    # 初始化并并行构建索引
    inverted_index_engine = InvertedIndex()
    inverted_index_engine.build_index_parallel(documents, chunk_size=2, max_workers=2)

    print("\n" + "=" * 50)
    # 测试 1：单词条检索
    search_keyword = "发货"
    doc_ids = inverted_index_engine.search_term(search_keyword)
    print(f"🔍 单词查询 ['{search_keyword}'] 命中的文档编号集合: {sorted(doc_ids)}")

    print("\n" + "=" * 50)
    # 测试 2：多词条布尔 AND 查询 (例如同时包含 "订单" 和 "发货")
    multi_keywords = ["订单", "发货"]
    and_results = inverted_index_engine.boolean_search_and(multi_keywords)

    print(f"🔍 布尔 AND 查询 同时包含 {multi_keywords} 的文档列表:")
    for res in and_results:
        print(f"  • [Doc ID {res['doc_id']}]: {res['content']}")