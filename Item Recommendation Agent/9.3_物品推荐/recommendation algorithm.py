import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# 模拟数据集：包含商品ID及其描述
data = {
    'item_id': [101, 102, 103, 104],
    'description': [
        "A high-quality smartphone with great camera",
        "A budget-friendly phone with basic features",
        "A powerful laptop for professionals",
        "A lightweight laptop for students"
    ]
}

# 构建 DataFrame
df = pd.DataFrame(data)

# ------------------- 1. 特征抽取（TF-IDF 向量化） -------------------
# 使用 TF-IDF 对物品描述进行向量化，自动过滤英文停用词（如 a, with, for 等）
vectorizer = TfidfVectorizer(stop_words='english')
item_vectors = vectorizer.fit_transform(df['description'])

print("--- 词汇表（提取的特征词） ---")
print(vectorizer.get_feature_names_out())

print("\n--- TF-IDF 矩阵 ---")
print(item_vectors.toarray())

# ------------------- 2. 相似度计算 -------------------
# 计算物品之间的余弦相似度
similarity_matrix = cosine_similarity(item_vectors)

# 构建相似度矩阵 DataFrame，以 item_id 为索引和列名
similarity_df = pd.DataFrame(similarity_matrix, index=df['item_id'], columns=df['item_id'])

print("\n--- 物品相似度矩阵 ---")
print(similarity_df)


# ------------------- 3. 相似物品推荐函数 -------------------
def recommend_similar_items(item_id, similarity_df, top_n=2):
    """
    基于物品 ID 推荐最相似的 top_n 个物品
    """
    if item_id not in similarity_df.index:
        raise ValueError(f"未找到物品 ID: {item_id}")

    # 先剔除目标物品自身，再按相似度降序排列取前 top_n 个
    similar_items = (
        similarity_df[item_id]
            .drop(index=item_id)
            .sort_values(ascending=False)
            .head(top_n)
    )
    return similar_items


# ------------------- 4. 运行推荐测试 -------------------
target_item = 101
recommendations = recommend_similar_items(target_item, similarity_df, top_n=2)

print(f"\n--- 与物品 {target_item} 最相似的推荐结果 ---")
print(recommendations)
