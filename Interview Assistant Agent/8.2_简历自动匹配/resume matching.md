resume matching.py代码实现了一个**简历与岗位匹配评估原型**，整体思路是先通过向量相似度算出匹配分数，再调用通义千问（`ChatTongyi`）生成 HR 风格的评估报告，最后按得分排序输出。

### 1. 整体架构与执行流程

代码主要分为四个部分：

* **环境与模型初始化：** 读取 `.env` 中的环境变量，配置 `logging` 日志输出，并实例化 `ChatTongyi` 模型客户端。
* **`NLPProcessor`（向量与相似度计算）：** 负责将文本转为向量并计算余弦相似度。
* **`ResumeMatcher`（匹配评分与报告生成）：** 组合简历字段与岗位描述（JD）计算加权得分，并请求大模型生成评估摘要。
* **`performance_monitor` 与 `main`（性能计时与主流程）：** 构造示例岗位和 3 份简历数据，统计整段 `main()` 的执行耗时并打印结果。

---

### 2. 核心模块逐段解析

#### 初始化与客户端配置

* `load_dotenv()` 会加载当前工作目录下的 `.env` 文件，方便在本地管理 `LLM_API_KEY`、`DASHSCOPE_API_KEY` 和 `LLM_MODEL_ID`（默认 `qwen-max`）。
* `temperature=0.2` 将采样温度设得较低，使每次生成的 HR 评估报告语气和重点更稳定。

#### `NLPProcessor` 类

* **`encode_text(text)`：** 当前使用的是**随机向量模拟**（768 维均匀随机数），并通过 `vec / np.linalg.norm(vec)` 做 L2 归一化，使向量模长为 1。这意味着它还没有接入真实的文本嵌入模型（Embedding Model），每次调用对同一段文本也会得到不同的随机向量。
* **`cosine_similarity(vec1, vec2)`：** 由于输入向量已经是单位向量，余弦相似度直接退化为点积 `np.dot(vec1, vec2)`。需要注意：`np.random.rand(768)` 生成的元素均大于 0，因此两个正向量点积通常落在约 `0.70` 到 `0.80` 之间，而不是完整的 `0~1` 均匀分布。
* **`semantic_similarity(text1, text2)`：** 串联调用 `encode_text` 与 `cosine_similarity`，并记录日志。

#### `ResumeMatcher` 类

* **`calculate_match_score(resume)`：**
* 分别计算简历 `summary` 与岗位描述的相似度（`summary_sim`），以及 `skills` 与岗位描述的相似度（`skill_sim`）。
* 按 `0.7 * summary_sim + 0.3 * skill_sim` 加权求和并保留 4 位小数。


* **`generate_ai_match_report(resume, score)`：**
* 将岗位要求、候选人姓名、简介、技能以及换算为百分制的得分（`score * 100`）填入 `HumanMessage`，配合 HR 专家角色的 `SystemMessage` 调用 `llm.invoke(...)`。
* 内置 `try...except` 兜底逻辑：一旦网络、密钥或接口调用异常，会记录错误日志并返回一段拼接的模板文本，避免整个批处理中断。


* **`match_resumes()`：** 遍历 `DataFrame` 逐条打分和生成报告，最后返回按 `score` 降序排列的新 `DataFrame`。

#### `performance_monitor` 与 `main()`

* `performance_monitor` 用 `@wraps(func)` 保留原函数元信息，在执行前后通过 `time.time()` 计算耗时并输出 `INFO` 日志。
* `main()` 准备了 Alice、Bob、Charlie 三份测试简历，运行匹配后按名次打印得分与评估报告。

---

### 3. 运行结果
<img width="1778" height="355" alt="3f9f48e3-2f59-4a06-aa69-f49e77d4f098" src="https://github.com/user-attachments/assets/b0088a5d-52c1-47b9-8a97-0a2b99c6dbef" />

---
### 4. 潜在问题与改进方向

这段代码适合作为**流程验证或教学 Demo**，但若要投入实际业务，有几个明显细节需要留意：

1. **向量是随机生成的，不具备真实语义：** `encode_text` 目前用 `np.random.rand(768)` 代替了真实向量化。接入 DashScope 的 `text-embedding` 模型或本地 Sentence-BERT 模型后，匹配分数才会反映真实的文本语义。
2. **存在重复计算与命名误差：** `calculate_match_score` 每次计算某位候选人时都会重新对 `self.job_description` 编码，岗位不变时可提前缓存 `job_vector`；另外 `skill_sim` 内部直接调用了 `semantic_similarity`，在当前随机向量实现下与 `cosine_similarity` 效果相同。
3. **串行调用大模型吞吐较低：** `match_resumes()` 是逐行同步调用 `llm.invoke`，简历量增大时总耗时会线性上升，后续可考虑批量或并发调用。
