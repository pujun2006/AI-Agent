collaborative filtering.py代码实现了一个**协同过滤推荐系统原型**，涵盖用户-物品评分矩阵构建、基于用户的协同过滤（UserCF）、基于物品的协同过滤（ItemCF）、基于 `TruncatedSVD` 的矩阵分解，以及使用 `surprise` 库的 `SVD` 模型生成 Top-N 推荐。

### 1. 整体执行流程

代码分为五个阶段：

* **数据预处理与矩阵构建：** 将 10 条交互记录透视为“用户 × 物品”评分矩阵，缺失交互填 `0`。
* **基于用户的协同过滤（UserCF）：** 计算用户间余弦相似度，用其他用户评分按相似度加权预测目标用户对未评分物品的得分。
* **基于物品的协同过滤（ItemCF）：** 转置矩阵后计算物品间余弦相似度，结合目标用户对已评分物品的打分预测未评分物品得分。
* **矩阵分解（`TruncatedSVD`）：** 将稀疏的用户-物品矩阵降维到 2 个隐向量维度。
* **Surprise 库推荐：** 借助 `surprise` 转换内部用户/物品 ID，训练 `SVD` 模型并筛选未评分物品按预估分排序输出。

---

### 2. 核心模块逐段解析

#### 阶段 1：数据预处理与矩阵构建

* `df.pivot_table(index='user_id', columns='item_id', values='rating').fillna(0)` 生成 5 行（用户 `1~5`）× 5 列（物品 `101~105`）的稠密矩阵。
* 将未评分位置统一填为 `0` 后，可直接用于 `cosine_similarity` 与 `TruncatedSVD` 矩阵运算，但也把“未评分”等同于“0 分”处理。

#### 阶段 2：基于用户的协同过滤（UserCF）

* `cosine_similarity(user_item_matrix)` 计算用户向量间的余弦相似度，封装为 `user_similarity_df`。
* `recommend_items_user_based` 针对指定 `user_id`：
* 取出其他用户的相似度权重 `sim_scores`，找出当前用户未评分物品掩码 `unrated_items`（值为 `0` 的列）。
* 通过 `user_item_matrix.drop(user_id).T.dot(sim_scores)` 计算分子（各物品在其余用户上的相似度加权评分和），再除以 `sim_scores.sum()` 做归一化（当相似度总和为 `0` 时除数回退为 `1` 避免除零错误）。
* 仅保留未评分物品并按预测分降序取前 `top_n` 个。



#### 阶段 3：基于物品的协同过滤（ItemCF）

* `cosine_similarity(user_item_matrix.T)` 计算物品向量间的余弦相似度，得到 `item_similarity_df`。
* `recommend_items_item_based` 针对指定 `user_id`：
* 分离出已评分物品（`rated_items`）与未评分物品（`unrated_items`）。
* 对每个未评分物品 `item`，取出它与该用户已评分物品的相似度 `sims`；若 `sims.sum() > 0`，计算 `(sims * rated_items).sum() / sims.sum()` 作为预测分，否则记为 `0`。
* 排序后返回 Top-N 推荐结果。



#### 阶段 4：使用 `TruncatedSVD` 降维

* `TruncatedSVD(n_components=2, random_state=42)` 对 `user_item_matrix` 执行奇异值分解降维，得到 `matrix_svd`（形状为 `(5, 2)` 的用户隐特征矩阵）。
* **注意：** 这段代码算出了 `matrix_svd`，但后续并未用它重建评分矩阵或输出推荐结果，属于中间特征/降维演示。

#### 阶段 5：使用 `surprise` 库实现 `SVD` 推荐

* `Reader(rating_scale=(1, 5))` 与 `Dataset.load_from_df(...)` 将原始 DataFrame 载入 `surprise` 数据格式；代码中虽然导入了 `train_test_split` 和 `accuracy`，但实际调用 `data.build_full_trainset()` 使用全量数据训练了 `svd_model = SVD(random_state=42)`。
* `surprise_recommend` 展示了库中典型的 ID 映射逻辑：
* 用 `trainset.to_inner_uid(raw_user_id)` 将外部 `user_id` 转为内部索引 `inner_uid`。
* 从 `trainset.ur[inner_uid]`（用户评分记录列表 `(inner_iid, rating)`）收集已评分物品的内部 ID 集合 `user_rated_inner_iids`。
* 遍历 `trainset.all_items()`，跳过已评分物品，将未评分项转回原始 `raw_iid` 后调用 `svd_model.predict(raw_user_id, raw_iid)` 获取预估分 `pred.est`，排序后返回 Top-N。



---

### 3. 运行结果
<img width="915" height="369" alt="35330a0d-5d3d-498b-822c-c861f5fc4fce" src="https://github.com/user-attachments/assets/1a2645a7-fe58-4121-a748-b226e49ffe0c" />

---
### 4. 潜在问题与改进方向

当前脚本适合对比不同协同过滤与矩阵分解思路的 API 用法，但应用于实际推荐场景时需注意以下几点：

1. **未评分填 `0` 对相似度与均值的干扰：** 在余弦相似度与加权平均中，把未评分当作 `0` 会拉低向量内积与预测均值；更严谨的做法常结合中心化（减去用户/物品平均分）或仅在共同评分物品上计算相似度。
2. **第 4 步 `TruncatedSVD` 结果未衔接后续输出：** 若想利用 `TruncatedSVD` 做推荐，通常需将用户隐向量与物品隐向量（`svd.components_.T`）相乘还原近似评分矩阵，再过滤已评分物品。
3. **缺少离线评估与冷启动处理：** 导入的 `train_test_split` 与 `accuracy`（如 RMSE/MAE）尚未接入验证流程；同时当新用户或新物品不在 `trainset` 中时，`to_inner_uid` 会抛出 `ValueError`，需提前做好冷启动兜底。
