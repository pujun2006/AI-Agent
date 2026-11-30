import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD
from surprise import Dataset, Reader, SVD, accuracy
from surprise.model_selection import train_test_split

# 模拟用户-物品评分数据
data = {
    'user_id': [1, 1, 2, 2, 3, 3, 4, 4, 5, 5],
    'item_id': [101, 102, 101, 103, 102, 104, 103, 105, 104, 105],
    'rating': [5, 3, 4, 2, 4, 5, 3, 4, 4, 2]
}
df = pd.DataFrame(data)

# ------------------- 1. 数据预处理与矩阵构建 -------------------
user_item_matrix = df.pivot_table(index='user_id', columns='item_id', values='rating').fillna(0)

# ------------------- 2. 基于用户的协同过滤实现（加权修正） -------------------
user_similarity = cosine_similarity(user_item_matrix)
user_similarity_df = pd.DataFrame(user_similarity, index=user_item_matrix.index, columns=user_item_matrix.index)


def recommend_items_user_based(user_id, user_item_matrix, user_similarity_df, top_n=2):
    # 获取其他用户的相似度权重
    sim_scores = user_similarity_df.loc[user_id].drop(user_id)

    # 未评分的物品矩阵
    unrated_items = user_item_matrix.loc[user_id] == 0

    # 相似度加权评分计算: Sum(sim * rating) / Sum(sim)
    weighted_ratings = user_item_matrix.drop(user_id).T.dot(sim_scores)
    sum_sim = sim_scores.sum()

    predicted_ratings = weighted_ratings / (sum_sim if sum_sim != 0 else 1)

    # 过滤出未评分物品并排序
    recommendations = predicted_ratings[unrated_items.values]
    return recommendations.sort_values(ascending=False).head(top_n)


print("基于用户的推荐：\n", recommend_items_user_based(1, user_item_matrix, user_similarity_df))

# ------------------- 3. 基于物品的协同过滤实现（归一化修正） -------------------
item_similarity = cosine_similarity(user_item_matrix.T)
item_similarity_df = pd.DataFrame(item_similarity, index=user_item_matrix.columns, columns=user_item_matrix.columns)


def recommend_items_item_based(user_id, user_item_matrix, item_similarity_df, top_n=2):
    user_ratings = user_item_matrix.loc[user_id]
    rated_items = user_ratings[user_ratings > 0]

    # 预测未评分物品
    unrated_items = user_ratings[user_ratings == 0].index
    predictions = {}

    for item in unrated_items:
        sims = item_similarity_df.loc[item, rated_items.index]
        if sims.sum() > 0:
            predictions[item] = (sims * rated_items).sum() / sims.sum()
        else:
            predictions[item] = 0

    rec_series = pd.Series(predictions)
    return rec_series.sort_values(ascending=False).head(top_n)


print("\n基于物品的推荐：\n", recommend_items_item_based(1, user_item_matrix, item_similarity_df))

# ------------------- 4. 使用矩阵分解优化协同过滤 -------------------
svd = TruncatedSVD(n_components=2, random_state=42)
matrix_svd = svd.fit_transform(user_item_matrix)

# ------------------- 5. 使用 Surprise 库处理推荐（修正内部 ID 逻辑） -------------------
reader = Reader(rating_scale=(1, 5))
data = Dataset.load_from_df(df[['user_id', 'item_id', 'rating']], reader)

# 简易演示使用全量训练集（或调大 test_size 比例）
trainset = data.build_full_trainset()
svd_model = SVD(random_state=42)
svd_model.fit(trainset)


def surprise_recommend(raw_user_id, trainset, svd_model, top_n=2):
    # 转换为 Surprise 内部 ID
    inner_uid = trainset.to_inner_uid(raw_user_id)

    # 找出该用户已评分的内部 item ID
    user_rated_inner_iids = set([j for (j, _) in trainset.ur[inner_uid]])

    # 预测所有未评分物品
    predictions = []
    for inner_iid in trainset.all_items():
        if inner_iid not in user_rated_inner_iids:
            raw_iid = trainset.to_raw_iid(inner_iid)
            pred = svd_model.predict(raw_user_id, raw_iid)
            predictions.append((raw_iid, pred.est))

    predictions.sort(key=lambda x: x[1], reverse=True)
    return predictions[:top_n]


print("\n基于 Surprise 库的推荐：\n", surprise_recommend(1, trainset, svd_model))
