Intelligent Customer Service.py代码实现了一个**基于规则意图路由 + 大模型兜底（LangChain + 通义千问 `ChatTongyi`）的智能客服原型**，并同时提供了**本地命令行交互**与 **Flask HTTP Webhook 接口**两种运行方式。

---

### 一、 整体架构概览

整个系统分为三层：

1. **业务服务层（`RecommendationSystem`、`OrderManagement`）**：负责商品推荐、订单号提取、订单状态查询与退款申请模拟。
2. **智能体核心层（`TongyiChatbot`）**：负责意图识别、路由分发、对话历史（`messages`）维护以及调用通义千问模型处理通用问答。
3. **接入与交互层（Flask `/webhook` 与 `terminal_interaction`）**：对外暴露 HTTP JSON 接口，或在终端中循环对话；全局日志写入 `integrated_bot.log`。

---

### 二、 模块与核心逻辑详解

#### 1. 环境初始化与日志配置

* `load_dotenv()` 读取 `.env` 文件中的环境变量（如 `LLM_API_KEY`、`LLM_MODEL_ID`）。
* `logging.basicConfig(...)` 将 `INFO` 及以上级别的日志写入 `integrated_bot.log`，记录上下文更新与 API 调用异常。

#### 2. 业务逻辑服务模块

* **`RecommendationSystem`**：
* `products` 字典维护了 `electronics`、`books`、`clothes` 三类商品列表。
* `recommend(category)` 在分类存在时使用 `random.sample` 随机抽取最多 2 件商品；不存在则返回 `"暂无推荐商品"`。


* **`OrderManagement`**：
* `extract_order_id(text)` 通过正则 `\d+` 提取文本中的第一段连续数字作为订单号。
* `query_order(text)` 与 `process_refund(text)` 根据是否提取到订单号返回模拟处理结果或提示补充订单号。



#### 3. 核心智能体 `TongyiChatbot`

* **模型初始化**：使用 `ChatTongyi` 加载模型（默认 `qwen-max`），传入 `dashscope_api_key` 与 `temperature=0.7`。
* **上下文管理（`add_to_context`）**：
* 将用户输入转为 `HumanMessage`，助手回复转为 `AIMessage`，初始包含一条 `SystemMessage` 设定客服人设。
* 当 `len(self.messages)` 超过 `max_context_length + 1` 时，保留 `self.messages[0]`（系统提示词）并截取最新的 `max_context_length` 条消息，防止上下文无限增长。


* **意图识别与分发（`identify_intent`、`handle_user_input`）**：
* 先按 `self.intents` 字典做子串关键词匹配（`any(kw in user_input for kw in keywords)`）。注意：字典遍历顺序决定优先级，若一句话同时命中多个关键词，会返回较早匹配的意图；另外 `"学python"` 为小写匹配，大小写敏感。
* 命中业务意图时直接执行本地业务方法并写入上下文；未命中时走 `general_llm`，调用 `self.llm.invoke(self.messages)` 获取大模型回复。



#### 4. Flask 服务与终端交互

* **`POST /webhook`**：接收 JSON `{"message": "..."}`。若 `message` 为空返回 HTTP `400`；否则调用 `bot.handle_user_input(...)`，并用 `json.dumps(..., ensure_ascii=False)` 返回 UTF-8 编码的中文 JSON。
* **`terminal_interaction()`**：启动 `while True` 命令行循环，输入 `exit` 或 `quit` 退出。

---

### 三、 运行结果
<img width="631" height="200" alt="31b6c5a4-edb2-4c8f-b019-cd1805cac86c" src="https://github.com/user-attachments/assets/42663604-cc7a-4538-8d70-5bf75e88982c" />

---
### 四、 潜在问题与改进建议

当前代码适合教学演示或轻量原型，若用于生产环境，有几个明显细节需要注意：

1. **单实例共享状态（多用户并发串话）**：全局只有一个 `bot = TongyiChatbot()` 实例，其 `self.messages` 是共享的。当多个用户同时请求 `/webhook` 时，不同用户的对话历史会混在一起；生产中应按 `session_id` / `user_id` 隔离上下文。
2. **规则匹配局限性**：纯子串匹配对同义表达、错别字或复杂多意图支持有限（例如先问“推荐手机”再问“那便宜点的呢”，若未走 LLM 或未结合上下文会较生硬），可考虑引入大模型结构化意图分类或 Tool Calling。
3. **异步与阻塞**：Flask 默认开发服务器及同步 `llm.invoke` 在高并发下吞吐有限，正式部署建议使用 Gunicorn/Uvicorn 或异步接口，并避免将敏感密钥硬编码或误提交到版本库。
