import time
import random
import threading
from functools import wraps
from typing import Dict, List, Any, Optional


# ==========================================
# 1. 缓存管理器 (设计模式与逻辑修复)
# ==========================================
class CacheManager:
    """缓存管理器，用于查询结果缓存和命中率监控。"""

    def __init__(self):
        # 修复：改用标准 dict，避免 defaultdict 自动生成默认值干扰判空
        self._cache: Dict[str, Any] = {}

    def set(self, key: str, value: Any):
        """将查询结果存入缓存。"""
        self._cache[key] = value
        print(f"📌 [Cache] 结果已存入缓存: '{key}'")

    def get(self, key: str) -> Optional[Any]:
        """从缓存中获取查询结果。"""
        return self._cache.get(key)

    def contains(self, key: str) -> bool:
        """检查缓存中是否存在结果。"""
        return key in self._cache


cache_manager = CacheManager()


def cache_result(func):
    """装饰器：缓存查询结果以减少重复索引查询。"""

    @wraps(func)
    def wrapper(*args, **kwargs):
        # 兼容类方法：args[0] 为 self，args[1] 为 query；或者通过 kwargs 传入 query
        query = kwargs.get("query") if "query" in kwargs else (args[1] if len(args) > 1 else args[0])

        if cache_manager.contains(str(query)):
            print(f"🚀 [Cache] 命中缓存，直接返回结果: '{query}'")
            return cache_manager.get(str(query))

        result = func(*args, **kwargs)
        cache_manager.set(str(query), result)
        return result

    return wrapper


# ==========================================
# 2. 索引模块 (支持中文字符拆分与去重)
# ==========================================
class InvertedIndex:
    """倒排索引类，支持关键词/单字搜索。"""

    def __init__(self):
        self.index: Dict[str, set] = {}

    def build_index(self, documents: List[str]):
        """构建倒排索引（简易分词：支持中文单字/词切分与文档 ID 去重）。"""
        for doc_id, content in enumerate(documents):
            # 简化版中文切词：按字拆分（实际生产环境建议用 jieba.cut）
            words = set(content) | set(content.split())
            for word in words:
                if word not in self.index:
                    self.index[word] = set()
                self.index[word].add(doc_id)

    def search(self, query: str) -> List[int]:
        """在倒排索引中查询关键词，返回匹配的 doc_id 列表。"""
        return list(self.index.get(query, set()))


class VectorIndex:
    """向量索引类，支持语义检索。"""

    def __init__(self):
        self.vectors = {}

    def add_vector(self, text: str, vector: List[float], metadata: Dict):
        """添加向量数据到索引中。"""
        self.vectors[text] = {"vector": vector, "metadata": metadata}

    def search_vector(self, query_vector: List[float], top_k=2) -> List[Dict]:
        """模拟基于向量的语义检索。"""
        return [
                   {"text": "订单已发货", "metadata": {"status": "shipped"}, "score": 0.92},
                   {"text": "订单处理中", "metadata": {"status": "processing"}, "score": 0.85}
               ][:top_k]


# ==========================================
# 3. 业务逻辑与安全模块
# ==========================================
class QueryHandler:
    """查询处理器，整合倒排索引与向量索引。"""

    def __init__(self):
        self.inverted_index = InvertedIndex()
        self.vector_index = VectorIndex()

    @cache_result
    def search(self, query: str) -> Dict[str, Any]:
        """基于倒排索引和向量索引进行混合搜索。"""
        print(f"🔍 [Search] 正在执行底层索引查询: '{query}'...")
        keyword_results = self.inverted_index.search(query)
        # 模拟生成 10 维 Query Embedding 并搜索
        vector_results = self.vector_index.search_vector([random.random() for _ in range(10)])
        return {"keyword_doc_ids": keyword_results, "vector_results": vector_results}


def async_update_index(index: InvertedIndex, new_documents: List[str]) -> threading.Thread:
    """真正非阻塞的后台线程索引更新。"""

    def update():
        print("⚙️ [Async] 后台开始构建倒排索引...")
        time.sleep(0.5)  # 模拟 IO/计算 耗时
        index.build_index(new_documents)
        print("✅ [Async] 后台索引更新完成！")

    thread = threading.Thread(target=update, daemon=True)
    thread.start()
    return thread  # 返回 thread 供有需要的调用方做 join


class SecurityManager:
    """安全管理类，处理访问控制。"""

    def __init__(self):
        self.authorized_users = {"admin": "1234"}

    def authenticate(self, user: str, password: str) -> bool:
        """验证用户身份。"""
        return self.authorized_users.get(user) == password


class KnowledgeBase:
    """主知识库类，管理索引、查询和缓存。"""

    def __init__(self):
        self.query_handler = QueryHandler()
        self.security_manager = SecurityManager()

    def query(self, user: str, password: str, query: str) -> Dict[str, Any]:
        """验证用户身份并执行查询。"""
        if not self.security_manager.authenticate(user, password):
            raise PermissionError("❌ Unauthorized Access: 身份验证失败！")
        return self.query_handler.search(query)


# ==========================================
# 4. 执行日志装饰器与主程序
# ==========================================
# 修复 Bug 1: 必须为 wraps 传入 func 参数
def log_execution(func):
    """装饰器：记录函数执行时间。"""

    @wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        print(f"⏱️ [{func.__name__}] 执行耗时: {end_time - start_time:.4f} 秒\n")
        return result

    return wrapper


@log_execution
def main():
    """主程序入口，模拟系统操作。"""
    kb = KnowledgeBase()
    documents = ["订单已发货", "订单处理中", "客户取消了订单"]

    # 1. 启动后台异步更新索引，并等待更新结束以供演示
    update_thread = async_update_index(kb.query_handler.inverted_index, documents)
    update_thread.join()  # 仅在 main 入口显式等待索引构建完毕后再查

    # 2. 第一次查询（触发底层查询并写入缓存）
    try:
        print("--- 第一次查询 ('订单') ---")
        res1 = kb.query("admin", "1234", "订单")
        print(f"结果: {res1}\n")
    except PermissionError as e:
        print(e)

    # 3. 第二次查询相同的 Key（验证命中缓存）
    try:
        print("--- 第二次查询 ('订单' - 期望命中缓存) ---")
        res2 = kb.query("admin", "1234", "订单")
        print(f"结果: {res2}\n")
    except PermissionError as e:
        print(e)


if __name__ == "__main__":
    main()
