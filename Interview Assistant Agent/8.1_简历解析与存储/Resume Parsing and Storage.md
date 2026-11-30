Resume Parsing and Storage.py代码实现了一个**基于通义千问（Qwen）大模型与 `asyncpg` 异步连接池的自动化简历解析与入库流水线**。整体流程是：输入非结构化简历文本 $\rightarrow$ 大模型抽取并经 Pydantic 校验 $\rightarrow$ 异步写入 PostgreSQL 的 `resumes` 表，并在数据库异常时通过 SMTP 发送告警邮件。

---

### 一、 核心模块拆解

#### 1. 配置管理与全局初始化

* **环境变量与日志**：调用 `load_dotenv()` 读取通义千问 API Key（兼容 `LLM_API_KEY` 和 `DASHSCOPE_API_KEY`），并配置标准输出日志格式。
* **LLM 客户端**：使用 `ChatTongyi` 初始化模型（默认 `qwen-max`），`temperature=0.1` 偏向确定性输出，适合结构化信息抽取。
* **数据库与告警配置**：`DB_CONFIG` 直接硬编码了连接参数；`ADMIN_EMAIL` 定义了异常通知接收邮箱。

#### 2. 数据模型定义（`ResumeSchema`）

* 继承自 Pydantic `BaseModel`，约束提取结果的结构与类型：
* `name`、`phone`：可选字符串（`Optional[str]`）。
* `email`：可选邮箱类型（`Optional[EmailStr]`），会自动校验邮箱格式。
* `skills`：字符串列表（`List[str]`），默认空列表。



#### 3. 智能简历解析器（`QwenResumeParser`）

* 通过 `SystemMessage` 约束输出纯 JSON，清理可能包裹的 ````json` 或 ````` 代码块标记后，用 `json.loads` 解析并传入 `ResumeSchema(**data)` 完成类型校验。
* 若调用模型或解析 JSON 失败，捕获异常并降级返回空的 `ResumeSchema()`，避免单条简历异常导致程序直接崩溃。

#### 4. PostgreSQL 异步管理器（`PostgresDatabaseManager`）

* **`connect()`**：使用 `asyncpg.create_pool(**DB_CONFIG)` 创建连接池，并自动调用 `_init_tables()` 建表（`skills` 字段采用 PostgreSQL 原生数组类型 `TEXT[]`）。
* **`save_resume()`**：从连接池获取连接（`async with self.pool.acquire()`），通过参数化查询（`$1` ~ `$4`）写入数据，防止 SQL 注入。
* **`close()`**：在 `finally` 中关闭连接池，释放资源。
* **`_alert_admin()`**：连接或写入失败时，尝试通过本机 `localhost` 的 SMTP 服务向管理员发送告警邮件。

#### 5. 性能监控与主流程（`performance_monitor` & `process_resume_pipeline`）

* `performance_monitor` 是异步装饰器，记录被装饰协程的执行耗时（秒）。
* `process_resume_pipeline` 串行执行“LLM 解析 $\rightarrow$ 建池与建表 $\rightarrow$ 写入数据 $\rightarrow$ 关闭连接池”。

---

### 二、 运行结果
<img width="853" height="485" alt="989955a5-4d18-496c-adf0-d269d553b2a9" src="https://github.com/user-attachments/assets/0b3d1f56-4f55-41d3-9997-036fe644331c" />
<img width="1174" height="109" alt="e52bfde7-94a2-4d44-88ff-7be175606d70" src="https://github.com/user-attachments/assets/5c0b6fe7-9949-4ac9-a715-5850f82261fb" />

---
### 三、 潜在问题与改进建议

1. **同步阻塞调用混入异步协程**
* `process_resume_pipeline` 是 `async` 函数，但内部调用的 `QwenResumeParser.parse()` 是同步阻塞的 `llm.invoke()`。单条运行影响不大，但在高并发或批量处理时会阻塞事件循环，建议改用 `await llm.ainvoke(...)` 或将解析改为 `async def parse(...)`。


2. **连接池每次运行都重建与销毁**
* 当前每次执行 `process_resume_pipeline` 都会新建连接池、建表并关闭。如果是 Web 服务或批量任务，建议将 `PostgresDatabaseManager` 提升为全局单例/生命周期托管对象，建表逻辑也可只在启动时执行一次。


3. **敏感信息硬编码与 SMTP 配置**
* `DB_CONFIG["password"]` 直接写在代码中，建议迁移至环境变量或配置文件；同时 `_alert_admin` 连接 `smtplib.SMTP("localhost")`，若运行环境未开启本地邮件中继（MTA），告警会失败，实际生产中通常需要配置 SMTP 服务器地址、端口、账号密码或替换为 Webhook/企业微信/钉钉告警。


4. **JSON 提取鲁棒性与字段缺失处理**
* 如果大模型输出中混有前后解释文字，简单的 `split("```")` 可能不够稳妥，可配合正则提取 `{...}`；另外若 LLM 返回 `"None"` 字符串而非 `null`，需注意 Pydantic 是否按预期处理。
