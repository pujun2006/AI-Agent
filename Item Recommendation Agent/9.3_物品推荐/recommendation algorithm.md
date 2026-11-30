recommendation algorithm.py代码实现了一个**基于文本内容的相似物品推荐原型**。它通过 **TF-IDF** 将商品描述文本转换为数值向量，再用**余弦相似度**衡量商品之间的文本相似程度，最后根据目标商品 ID 输出最相似的 `top_n` 个候选商品。

### 1. 整体执行流程

代码分为四个阶段：

* **数据准备：** 构造包含 4 个商品 ID（`101~104`）和对应英文描述的 `pandas.DataFrame`（其中 `101`、`102` 偏向手机，`103`、`104` 偏向笔记本电脑）。
* **特征抽取（TF-IDF 向量化）：** 过滤英文停用词后，将每条商品描述映射为词频-逆文档频率（TF-IDF）向量。
* **相似度计算：** 对 TF-IDF 向量矩阵计算两两之间的余弦相似度，生成以 `item_id` 为行列索引的相似度方阵。
* **相似物品推荐与测试：** 封装 `recommend_similar_items` 函数排除自身后排序取 Top-N，并以商品 `101` 为例打印推荐结果。

---

### 2. 核心步骤逐段解析

#### 阶段 1：特征抽取（TF-IDF 向量化）

* `TfidfVectorizer(stop_words='english')` 会自动将文本转小写、分词、剔除常见英文停用词（如 `a`、`with`、`for` 等），并计算每个词的 TF-IDF 权重。
* `vectorizer.fit_transform(df['description'])` 同时完成词表构建与文本向量化，返回稀疏矩阵 `item_vectors`。
* `vectorizer.get_feature_names_out()` 列出最终保留的特征词表（按字母升序排列）；`item_vectors.toarray()` 将稀疏矩阵转为稠密二维数组，便于直观查看每个商品在各词汇上的权重。

#### 阶段 2：相似度计算

* `cosine_similarity(item_vectors)` 计算 4 个商品向量两两之间的余弦相似度，输出 `4 × 4` 的矩阵 `similarity_matrix`，取值范围通常在 `0` 到 `1` 之间（数值越大表示词分布越相似，对角线自身相似度为 `1.0`）。
* 将其包装为 `similarity_df`，行和列都设为 `df['item_id']`，后续可直接通过 `item_id` 索引查询。

#### 阶段 3：相似物品推荐函数

* `recommend_similar_items(item_id, similarity_df, top_n=2)` 先校验 `item_id` 是否存在于 `similarity_df.index` 中，不存在则抛出 `ValueError`。
* 接着执行 `similarity_df[item_id].drop(index=item_id).sort_values(ascending=False).head(top_n)`：
* `.drop(index=item_id)` 排除商品自身（否则与自己相似度为 `1.0` 会排在第一位）。
* 按相似度降序排列并截取前 `top_n` 条结果返回。



#### 阶段 4：运行推荐测试

* 设定 `target_item = 101`（`"A high-quality smartphone with great camera"`），调用函数获取最相似的 2 个商品并打印；在当前样例中，同样与手机相关的 `102`（`"A budget-friendly phone with basic features"`）会排在最前面。
<img width="761" height="700" alt="6ef9c9c0-6ba5-4f12-afc4-dd8efaa66d5b" src="https://github.com/user-attachments/assets/90c9bc2a-1922-40ff-9836-5248765f8a67" />
<img width="365" height="130" alt="1a2b59c5-2403-40ea-ad86-a27553269706" src="https://github.com/user-attachments/assets/97a79eee-0e70-4a85-9cea-328ae72488e5" />


---

### 3. 潜在问题与改进方向

这份代码非常适合理解基于内容推荐（Content-Based Filtering）的向量化与相似度检索链路，但在实际业务中需注意以下几点：

1. **仅依赖字面词重叠，缺乏深层语义：** TF-IDF 基于词项匹配，无法识别同义词或隐含关联（例如 `"smartphone"` 与 `"phone"` 靠字面词出现，但 `"iOS"` 与 `"iPhone"` 若未同现则难以关联）；中文场景需替换为中文分词（如 `jieba`）或接入预训练 Embedding 模型。
2. **描述较短时稀疏度高、相似度可能全为 0：** 当两个商品描述没有共同特征词时，余弦相似度为 `0`，排序时可能出现大量并列 `0` 分的“盲猜”推荐，可结合商品类目、价格区间或多字段加权拼接文本提升区分度。
3. **缺少用户个性化与多样性控制：** 纯基于物品描述相似度只能做“看了又看 / 相似商品”，无法反映具体用户的历史偏好，也容易把相似商品集中推给同一用户，线上通常会与协同过滤或排序模型结合使用。
