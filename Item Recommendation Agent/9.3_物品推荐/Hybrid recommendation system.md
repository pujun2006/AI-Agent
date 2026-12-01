Hybrid recommendation system.py代码实现了一个**多路召回与加权融合的混合推荐系统原型**，将此前分散的协同过滤（SVD）、基于内容推荐（TF-IDF + 余弦相似度）以及大语言模型（通义千问 `ChatTongyi`）整合进统一框架，输出带分项得分拆解的 Top-N 推荐表。

### 1. 整体架构与执行流程

代码分为三个层次：

* **环境与基础工具：** 加载 `.env` 配置并初始化 `ChatTongyi`（默认 `qwen-max`）；定义 `performance_monitor` 装饰器统计核心推荐方法的耗时。
* **三大子推荐模块：**
* `QwenLLMRecommender`：根据自然语言需求在候选商品 ID 列表中筛选匹配项。
* `ContentBasedRecommender`：基于商品描述的 TF-IDF 向量计算余弦相似度。
* `CollaborativeFilteringRecommender`：基于 `surprise.SVD` 预测用户对各物品的评分。


* **混合调度与演示入口（`HybridRecommendationSystem` 与 `__main__`）：** 将三路信号归一化后按权重线性加权，合并商品描述并排序输出。

---

### 2. 核心模块逐段解析

#### 基础工具：`performance_monitor`

* 使用 `@wraps(func)` 保留原函数名与元信息，围绕目标方法记录 `time.time()` 前后差值，在控制台打印毫秒级精度（`{elapsed:.3f} 秒`）的耗时日志。

#### 子模块一：`QwenLLMRecommender`

* **`recommend(query, valid_item_ids)`：** 构造提示词将 `valid_item_ids` 约束为候选池，要求模型仅输出英文逗号分隔的 ID 字符串。
* **结果清洗与容错：** 对返回文本按逗号拆分后，校验 `.strip().isdigit()` 且存在于 `valid_item_ids` 中，过滤掉模型可能附加的解释文字或越界 ID；若发生 API 异常则捕获打印并返回空列表 `[]`。

#### 子模块二：`ContentBasedRecommender`

* 在初始化时完成 `TfidfVectorizer(stop_words='english')` 拟合与全量商品的 `cosine_similarity` 矩阵计算，并建立 `id_to_idx` 映射。
* **`get_similarity_scores(item_id)`：** 返回指定商品与所有商品的余弦相似度 `Series`；若 `item_id` 不存在，返回全 `0.0` 的 `Series` 作为兜底。

#### 子模块三：`CollaborativeFilteringRecommender`

* 使用 `Reader(rating_scale=(1, 5))` 与 `Dataset.load_from_df` 加载评分表，调用 `build_full_trainset()` 训练 `SVD(random_state=42)`。
* **`predict_user_ratings(user_id, all_item_ids)`：** 遍历所有候选商品 ID，调用 `self.svd_model.predict(user_id, item_id).est` 生成预测评分 `Series`。

#### 核心调度：`HybridRecommendationSystem.recommend`

* **三路得分对齐与归一化：**
1. 协同过滤得分：`cf_raw_scores / 5.0` 将 1~5 分制粗略映射到 `0~1` 区间。
2. 内容相似度得分：直接取当前浏览商品 `target_item_id` 对应的余弦相似度（`0~1`）。
3. 大模型命中得分：初始化全 `0.0` 的 `Series`，若 `llm_item_ids` 非空，则将命中的商品位置设为 `1.0`。


* **加权融合与结果合并：** 默认权重为 `cf: 0.4, content: 0.3, llm: 0.3`（运行示例中传入 `0.35, 0.25, 0.40`），计算 `final_scores` 后与 `items_df` 做 `merge`，按 `hybrid_score` 降序截取前 `top_n` 行返回。

---

### 3. 运行结果
<img width="1111" height="356" alt="6bdfc735-4111-4abb-8ef9-b0af0ac63a26" src="https://github.com/user-attachments/assets/e8281f16-99d6-4461-a7e7-1d7e09250964" />

---
### 4. 潜在问题与改进方向

这段代码清晰展示了“多路特征/信号融合 + 统一打分排序”的架构思路，但在实际工程中还有几个值得注意的地方：

1. **三路信号量纲与语义不一致：** `llm_scores` 是二值命中（`0.0` 或 `1.0`），`content_scores` 是余弦相似度，而 `cf_normalized` 只是除以 `5.0`（当 `SVD` 预测值超出 `[1, 5]` 边界时可能略超 `1.0`）；若希望权重更有解释力，可考虑对各路分数做 Min-Max 或 Rank 归一化。
2. **当前浏览物品与自然语言意图的冲突：** 示例中用户正在浏览手机（`101`），但搜索意图却是要找高性能游戏/编程笔记本（`103`/`104`）；当 `content` 权重较高时，浏览物品的相似度会把结果拉向手机，真实场景中通常需根据“浏览页”还是“搜索页”动态调整权重。
3. **过滤已交互物品与异常细分：** 推荐结果中未剔除用户已经评分过的物品，实际推荐列表一般会过滤历史已购/已评项；此外，`QwenLLMRecommender` 的 `except Exception` 捕获范围较宽，建议将网络/限流异常与 JSON/字符串解析异常分开处理以便排查。
