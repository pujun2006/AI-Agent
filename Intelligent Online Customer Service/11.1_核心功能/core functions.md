core functions代码实现了一个基于 **Python + LangChain + 通义千问（`ChatTongyi`）** 的命令行智能客服原型。它结合了**规则路由**（处理订单查询、退货申请等确定性业务）与**大模型生成**（处理通用问答）。

---

### 一、 整体架构与工作流

`interact_with_user()` 接收用户输入后，先走关键词规则分流；命中业务规则就直接提取订单号并返回固定模板响应，未命中则走 `generate_response()` 维护对话上下文并调用通义千问模型。

| 环节 | 实现方式 | 作用 |
| --- | --- | --- |
| **配置与日志** | `dotenv` + `logging` | 从 `.env` 读取模型与密钥；将上下文变更与异常写入 `customer_service.log` |
| **意图路由** | 字符串包含判断（`if / elif / else`） | 区分“订单查询”、“退货/退款”与“通用问题” |
| **业务处理** | `_extract_order_id`（正则 `\d+`） | 提取数字订单号并返回模拟业务状态 |
| **大模型对话** | `ChatTongyi` + `self.messages` | 滑动窗口保留系统提示词与最近 10 条消息，调用 `invoke` 生成回复 |

---

### 二、 核心模块逐段解析

#### 1. 环境变量与日志配置

* `load_dotenv()` 会读取当前工作目录下 `.env` 中的环境变量，供后续 `os.getenv()` 获取 `LLM_MODEL_ID`（默认 `"qwen-max"`）和 `LLM_API_KEY`。
* `logging.basicConfig(...)` 将日志输出到 `customer_service.log`，记录时间、日志级别和消息内容，方便排查运行时异常。

#### 2. 初始化与上下文滑动窗口（`__init__` & `add_to_context`）

* `self.llm` 实例化 `ChatTongyi`，传入模型名称、DashScope API Key 和 `temperature=0.7`（在回复自然度与稳定性之间折中）。
* `self.messages` 以 `SystemMessage` 开头，设定客服人设；后续用户输入转为 `HumanMessage`，模型回复转为 `AIMessage`。
* 当 `len(self.messages) > 11` 时，执行 `self.messages = [self.messages[0]] + self.messages[-10:]`，即**始终保留第 0 条系统提示词 + 最近 10 条历史消息**，避免上下文无限增长导致 Token 消耗过高或超出窗口限制。

#### 3. 模型调用与异常处理（`generate_response`）

* 先把当前 `user_input` 加入 `self.messages`，再调用 `self.llm.invoke(self.messages)` 获取完整多轮对话结果。
* 拿到 `response.content.strip()` 后写入 `AIMessage` 到历史记录；若调用失败（如网络波动、Key 无效或额度不足），捕获 `Exception` 记入错误日志并返回兜底提示。

#### 4. 规则路由与订单号提取

* `_extract_order_id` 使用 `re.search(r'\d+', text)` 提取文本中第一段连续数字作为订单号。
* `handle_order_query` 和 `handle_return_request` 在提取到订单号后返回模拟业务结果；缺少数字时引导用户按示例格式输入。
* `interact_with_user` 中的路由条件为：
1. `"订单" in user_input and "退" not in user_input` → 订单查询
2. `"退货" in user_input or "退款" in user_input` → 退货申请
3. 其他输入 → `answer_faq` 调用大模型



---

### 三、 运行结果
<img width="659" height="369" alt="97879b51-7ac7-4eb3-bae2-128ed2ff76e2" src="https://github.com/user-attachments/assets/fff00f4a-a72f-42bd-bf98-db06511a2d1c" />

---
### 四、 当前实现的局限与可改进点

* **业务回复未写入上下文**：`handle_order_query` 和 `handle_return_request` 直接返回字符串，没有调用 `self.add_to_context("assistant", response)`。如果用户紧接着追问“这个订单什么时候能到？”，大模型看不到刚才那条订单状态回复。
* **关键词路由较脆弱**：例如输入“我想退掉这个订单”包含“订单”且不含“退货/退款”，会误入 `handle_order_query`；输入“退订单”因包含“退”会跳过第一分支，又因不包含“退货/退款”落入通用 FAQ。
* **订单号提取简单**：`r'\d+'` 会把“我买了2件商品，订单号是123456”里的 `2` 当成订单号。若订单号有固定长度或前缀，建议收紧正则或结合业务校验。
* **多用户并发隔离**：`self.messages` 存在实例属性上，适合单机单会话 CLI；若接入 Web 或多用户客服，需按 `session_id` 隔离状态或改用 LangChain 的消息历史管理机制。
