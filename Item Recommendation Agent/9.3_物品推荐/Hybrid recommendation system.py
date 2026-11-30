import os
import time
import pandas as pd
import numpy as np
from functools import wraps
from typing import List
from dotenv import load_dotenv

# Scikit-learn 相关组件
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Surprise 推荐算法库
from surprise import Dataset, Reader, SVD, accuracy
from surprise.model_selection import train_test_split as surprise_split

# LangChain 通义千问集成组件
from langchain_community.chat_models import ChatTongyi

# 1. 加载环境变量 (.env)
load_dotenv()

# 2. 初始化通义千问大模型
llm = ChatTongyi(
    model=os.getenv("LLM_MODEL_ID", "qwen-max"),
    dashscope_api_key=os.getenv("LLM_API_KEY"),
    temperature=0.7
)


# ==========================================
# 1. 基础工具与装饰器
# ==========================================
def performance_monitor(func):
    """性能监控装饰器：统计函数运行耗时"""

    @wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        elapsed = time.time() - start_time
        print(f"[{func.__name__}] 运行完成，耗时: {elapsed:.3f} 秒")
        return result

    return wrapper


# ==========================================
# 2. 核心推荐模块实现
# ==========================================

class QwenLLMRecommender:
    """基于 ChatTongyi (LangChain) 大语言模型的推荐模块"""

    def __init__(self, llm_instance: ChatTongyi):
        self.llm = llm_instance

    def recommend(self, query: str, valid_item_ids: List[int]) -> List[int]:
        """
        根据用户自然语言需求提示词生成推荐物品 ID 列表
        """
        prompt = (
            f"你是一个推荐系统助手。现有商品ID列表：{valid_item_ids}。\n"
            f"根据用户需求：\"{query}\"，从现有商品ID列表中挑选最符合的商品。\n"
            f"请仅以英文逗号分隔返回匹配的商品ID（例如: 103,104），不要输出任何其他说明文字。"
        )

        try:
            # 使用 ChatTongyi 对象的 invoke 方法发起调用
            response = self.llm.invoke(prompt)
            content = response.content.strip()

            # 解析 LLM 返回的 ID 字符串
            recommended_ids = [
                int(item.strip()) for item in content.split(",")
                if item.strip().isdigit() and int(item.strip()) in valid_item_ids
            ]
            return recommended_ids

        except Exception as e:
            print(f"[ChatTongyi API Error] 调用异常: {e}")
            return []


class ContentBasedRecommender:
    """基于文本描述内容 (TF-IDF + Cosine Similarity) 的推荐模块"""

    def __init__(self, items_df: pd.DataFrame):
        self.items_df = items_df.copy()
        self.vectorizer = TfidfVectorizer(stop_words='english')
        self.tfidf_matrix = self.vectorizer.fit_transform(self.items_df['description'])
        self.similarity_matrix = cosine_similarity(self.tfidf_matrix)

        # 建立 item_id 到矩阵行索引的映射字典
        self.id_to_idx = {item_id: idx for idx, item_id in enumerate(self.items_df['item_id'])}

    def get_similarity_scores(self, item_id: int) -> pd.Series:
        """获取指定物品与其他所有物品的内容相似度得分"""
        if item_id not in self.id_to_idx:
            return pd.Series(0.0, index=self.items_df['item_id'])

        target_idx = self.id_to_idx[item_id]
        scores = self.similarity_matrix[target_idx]
        return pd.Series(scores, index=self.items_df['item_id'])


class CollaborativeFilteringRecommender:
    """基于 SVD 矩阵分解与协同过滤模块"""

    def __init__(self, ratings_df: pd.DataFrame):
        self.ratings_df = ratings_df
        self.reader = Reader(rating_scale=(1, 5))
        self.data = Dataset.load_from_df(self.ratings_df[['user_id', 'item_id', 'rating']], self.reader)

        # 训练 SVD 模型
        self.trainset = self.data.build_full_trainset()
        self.svd_model = SVD(random_state=42)
        self.svd_model.fit(self.trainset)

    def predict_user_ratings(self, user_id: int, all_item_ids: List[int]) -> pd.Series:
        """预测指定用户对所有物品的评分得分"""
        predictions = {}
        for item_id in all_item_ids:
            pred_score = self.svd_model.predict(user_id, item_id).est
            predictions[item_id] = pred_score

        return pd.Series(predictions)


class HybridRecommendationSystem:
    """融合 协同过滤 + 内容推荐 + ChatTongyi 大模型 的统一混合推荐系统"""

    def __init__(self, ratings_df: pd.DataFrame, items_df: pd.DataFrame, llm_instance: ChatTongyi):
        self.ratings_df = ratings_df
        self.items_df = items_df
        self.all_item_ids = items_df['item_id'].tolist()

        # 初始化各推荐模块
        self.cf_module = CollaborativeFilteringRecommender(ratings_df)
        self.content_module = ContentBasedRecommender(items_df)
        self.qwen_module = QwenLLMRecommender(llm_instance)

    @performance_monitor
    def recommend(
            self,
            user_id: int,
            target_item_id: int,
            user_query: str,
            weights: dict = None,
            top_n: int = 3
    ) -> pd.DataFrame:
        """
        生成综合混合推荐结果
        """
        if weights is None:
            weights = {'cf': 0.4, 'content': 0.3, 'llm': 0.3}

        # 1. 协同过滤得分 (SVD 预测得分归一化)
        cf_raw_scores = self.cf_module.predict_user_ratings(user_id, self.all_item_ids)
        cf_normalized = cf_raw_scores / 5.0

        # 2. 内容相似度得分 (余弦相似度 0~1)
        content_scores = self.content_module.get_similarity_scores(target_item_id)

        # 3. ChatTongyi LLM 命中得分
        llm_item_ids = self.qwen_module.recommend(user_query, self.all_item_ids)
        llm_scores = pd.Series(0.0, index=self.all_item_ids)
        if llm_item_ids:
            llm_scores.loc[llm_item_ids] = 1.0

        # 4. 加权融合计算总得分
        final_scores = (
                cf_normalized * weights['cf'] +
                content_scores * weights['content'] +
                llm_scores * weights['llm']
        )

        # 5. 构建结果表格并返回
        result_df = pd.DataFrame({
            'item_id': final_scores.index,
            'hybrid_score': final_scores.values,
            'cf_score': cf_normalized.values,
            'content_score': content_scores.values,
            'llm_hit': llm_scores.values
        })

        # 合并商品详细信息
        result_df = result_df.merge(self.items_df, on='item_id')
        result_df = result_df.sort_values(by='hybrid_score', ascending=False).head(top_n)

        return result_df


# ==========================================
# 3. 主程序入口与运行演示
# ==========================================

if __name__ == "__main__":
    # 模拟数据准备
    ratings_data = {
        'user_id': [1, 1, 2, 2, 3, 3, 4, 4, 5, 5],
        'item_id': [101, 102, 101, 103, 102, 104, 103, 105, 104, 105],
        'rating': [5, 3, 4, 2, 4, 5, 3, 4, 4, 2]
    }

    items_data = {
        'item_id': [101, 102, 103, 104, 105],
        'description': [
            "High-end smartphone with excellent camera.",
            "Affordable phone with basic features.",
            "Laptop for gaming and professional use.",
            "Lightweight laptop for students.",
            "Noise-canceling wireless headphones."
        ]
    }

    ratings_df = pd.DataFrame(ratings_data)
    items_df = pd.DataFrame(items_data)

    print("=== 初始化混合推荐系统 ===")
    # 传入初始化的 ChatTongyi 对象 llm
    recommender_system = HybridRecommendationSystem(ratings_df, items_df, llm)

    # 测试参数
    test_user_id = 1
    test_target_item = 101  # 用户正在浏览 101 手机
    user_search_intent = "Looking for a high performance laptop for gaming and coding."

    print(f"\n为用户 {test_user_id} 生成推荐结果中...")
    print(f"交互物品 ID: {test_target_item}")
    print(f"用户自然语言意图: \"{user_search_intent}\"\n")

    # 执行混合推荐
    recommendation_results = recommender_system.recommend(
        user_id=test_user_id,
        target_item_id=test_target_item,
        user_query=user_search_intent,
        weights={'cf': 0.35, 'content': 0.25, 'llm': 0.40},
        top_n=3
    )

    # 打印最终排序结果
    print("\n================== 最终混合推荐结果表 ==================")
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', 1000)
    print(recommendation_results[['item_id', 'hybrid_score', 'cf_score', 'content_score', 'llm_hit', 'description']])
