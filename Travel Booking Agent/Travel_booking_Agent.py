import os
import json
import sys
import re
from typing import List, Optional, Dict, Any, Tuple, Union
from uuid import UUID

# 1. 采用最新 LangChain 规范导入模块
from langchain_community.chat_models import ChatTongyi
# ✅ 改从 langchain_classic 中导入
from langchain_classic.memory import ConversationTokenBufferMemory
from langchain_core.tools import render_text_description, StructuredTool
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.outputs import GenerationChunk, ChatGenerationChunk, LLMResult
from langchain_core.prompts import PromptTemplate
from pydantic import BaseModel, Field, ValidationError


# ==========================================
# 1. 定义 Mock 工具与函数
# ==========================================
def search_train_ticket(
        origin: str,
        destination: str,
        date: str,
        departure_time_start: str = "00:00",
        departure_time_end: str = "23:59"
) -> List[dict[str, str]]:
    """按指定条件查询火车票"""
    return [
        {
            "train_number": "G1234",
            "origin": origin,
            "destination": destination,
            "departure_time": f"{date} 08:00",
            "arrival_time": f"{date} 12:00",
            "price": "553.00",
            "seat_type": "二等座",
        },
        {
            "train_number": "G5678",
            "origin": origin,
            "destination": destination,
            "departure_time": f"{date} 18:30",
            "arrival_time": f"{date} 22:30",
            "price": "553.00",
            "seat_type": "二等座",
        }
    ]


def purchase_train_ticket(train_number: str) -> dict:
    """购买指定车次的火车票"""
    return {
        "result": "success",
        "message": "购买成功",
        "data": {
            "train_number": train_number,
            "seat_type": "二等座",
            "seat_number": "07车厢 17A"
        }
    }


search_train_ticket_tool = StructuredTool.from_function(
    func=search_train_ticket,
    name="查询火车票",
    description="查询指定日期、始发地和目的地可用的火车票。",
)

purchase_train_ticket_tool = StructuredTool.from_function(
    func=purchase_train_ticket,
    name="购买火车票",
    description="购买火车票。需要提供车次号(train_number)。",
)

finish_placeholder = StructuredTool.from_function(
    func=lambda: None,
    name="FINISH",
    description="用于表示任务完成的占位符工具"
)

tools = [search_train_ticket_tool, purchase_train_ticket_tool, finish_placeholder]

# ==========================================
# 2. 提示词 (Prompts) 与数据结构定义
# ==========================================
prompt_text = """
你是强大的 AI 火车票助手，可以使用工具与指令查询并购买火车票。
你的任务是:
{task_description}

你可以使用以下工具或指令，它们又称为动作或 actions:
{tools}

当前的任务执行记录:
{memory}

按照以下格式输出：
思考: 观察你的任务和执行记录，并思考你下一步应该采取的行动。
动作: 根据以下格式说明，输出你选择执行的动作/工具 JSON:
{format_instructions}
"""

final_prompt = """
你的任务是:
{task_description}

以下是你的思考过程和使用工具与外部资源交互的结果：
{memory}

你已经完成任务。现在请根据上述结果，向用户简要总结出你的最终处理结果（例如：车次信息、座位号等）。
直接给出最终回答，不要再包含思考过程。
"""


class Action(BaseModel):
    """结构化定义工具的属性"""
    name: str = Field(description="工具或指令名称")
    args: Optional[Dict[str, Any]] = Field(default_factory=dict, description="工具或指令参数，由参数名称和参数值组成的字典")


# ==========================================
# 3. 回调打印器与 Agent 主逻辑
# ==========================================
class MyPrintHandler(BaseCallbackHandler):
    """用于流式打字机效果输出 LLM 的思考过程"""

    def on_llm_new_token(
            self,
            token: str,
            *,
            chunk: Optional[Union[GenerationChunk, ChatGenerationChunk]] = None,
            run_id: UUID,
            parent_run_id: Optional[UUID] = None,
            **kwargs: Any,
    ) -> Any:
        sys.stdout.write(token)
        sys.stdout.flush()

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> Any:
        sys.stdout.write("\n")
        sys.stdout.flush()


class MyAgent:
    def __init__(
            self,
            llm: Optional[BaseChatModel] = None,
            tools: Optional[List[StructuredTool]] = None,
            prompt: str = "",
            final_prompt: str = "",
            max_thought_steps: Optional[int] = 10,
    ):
        # 默认优先使用通义千问模型，自动读取 DASHSCOPE_API_KEY 或 LLM_API_KEY
        if llm is None:
            api_key = os.getenv("DASHSCOPE_API_KEY") or os.getenv("LLM_API_KEY")
            model_name = os.getenv("LLM_MODEL_ID", "qwen-max")
            self.llm = ChatTongyi(
                model=model_name,
                dashscope_api_key=api_key,
                temperature=0.0
            )
        else:
            self.llm = llm

        self.tools = tools if tools is not None else []
        self.final_prompt = PromptTemplate.from_template(final_prompt)
        self.max_thought_steps = max_thought_steps
        self.output_parser = PydanticOutputParser(pydantic_object=Action)

        self.prompt = self.__init_prompt(prompt)
        self.llm_chain = self.prompt | self.llm | StrOutputParser()
        self.verbose_printer = MyPrintHandler()

    def __init_prompt(self, prompt: str) -> PromptTemplate:
        """初始化全局提示词模板"""
        return PromptTemplate.from_template(prompt).partial(
            tools=render_text_description(self.tools),
            format_instructions=self.__chinese_friendly(
                self.output_parser.get_format_instructions(),
            )
        )

    def run(self, task_description: str) -> str:
        """Agent 主控制循环"""
        thought_step_count = 0

        # 初始化 Token 级别的记忆缓冲区
        agent_memory = ConversationTokenBufferMemory(
            llm=self.llm,
            max_token_limit=4000,
        )
        agent_memory.save_context(
            {"input": "\ninit"},
            {"output": "\n开始"}
        )

        while thought_step_count < self.max_thought_steps:
            print(f"\n>>>> Round: {thought_step_count} <<<<")
            action, response = self.__step(
                task_description=task_description,
                memory=agent_memory
            )

            # 如果触发 FINISH，跳出循环
            if action.name == "FINISH":
                break

            # 执行工具
            observation = self.__exec_action(action)
            print(f"----\nObservation:\n{observation}")

            # 更新对话记忆
            self.__update_memory(agent_memory, response, observation)
            thought_step_count += 1

        if thought_step_count >= self.max_thought_steps:
            return "任务超过最大思考步数，未能在限定步数内完成。"
        else:
            # 执行生成最终回答
            final_chain = self.final_prompt | self.llm | StrOutputParser()
            reply = final_chain.invoke({
                "task_description": task_description,
                "memory": agent_memory.load_memory_variables({})["history"]
            })
            return reply

    def __step(self, task_description: str, memory: ConversationTokenBufferMemory) -> Tuple[Action, str]:
        """单步推理与解析"""
        response = ""
        memory_str = memory.load_memory_variables({})["history"]

        for s in self.llm_chain.stream({
            "task_description": task_description,
            "memory": memory_str
        }, config={"callbacks": [self.verbose_printer]}):
            response += s

        # 解析并清洗通义千问可能带有的 Markdown JSON 符号
        cleaned_response = self.__clean_json_output(response)
        action = self.output_parser.parse(cleaned_response)
        return action, response

    def __exec_action(self, action: Action) -> str:
        """执行具体工具操作"""
        observation = "未查找到对应工具"
        for tool in self.tools:
            if tool.name == action.name:
                try:
                    args = action.args if action.args is not None else {}
                    observation = tool.run(args)
                except ValidationError as e:
                    observation = f"工具参数校验失败: {str(e)}, args: {action.args}"
                except Exception as e:
                    observation = f"工具执行异常: {str(e)}, args: {action.args}"
                break
        return str(observation)

    @staticmethod
    def __update_memory(agent_memory, response, observation):
        agent_memory.save_context(
            {"input": response},
            {"output": "\n执行工具结果:\n" + str(observation)}
        )

    @staticmethod
    def __clean_json_output(text: str) -> str:
        """提取纯 JSON 文本，防止包含 ```json ... ``` 引起 Pydantic 报错"""
        json_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
        if json_match:
            return json_match.group(1)
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1:
            return text[start:end + 1]
        return text

    @staticmethod
    def __chinese_friendly(string: str) -> str:
        lines = string.split('\n')
        for i, line in enumerate(lines):
            if line.startswith('{') and line.endswith('}'):
                try:
                    lines[i] = json.dumps(json.loads(line), ensure_ascii=False)
                except Exception:
                    pass
        return '\n'.join(lines)


# ==========================================
# 4. 程序运行入口
# ==========================================
if __name__ == "__main__":
    # 配置你的 DashScope 密钥（如果没有写入系统环境变量，可以在代码中配置）
    # os.environ["DASHSCOPE_API_KEY"] = "sk-xxxxxxxxxxxxxxxx"

    if not os.getenv("DASHSCOPE_API_KEY") and not os.getenv("LLM_API_KEY"):
        print("⚠️ 提示: 请先设置 DASHSCOPE_API_KEY 环境变量！")

    my_agent = MyAgent(
        tools=tools,
        prompt=prompt_text,
        final_prompt=final_prompt,
    )

    task = "帮我查询2024年10月30日从北京到上海早上的火车票，并购买第一班车次"
    print(f"🎯 任务目标: {task}\n")

    reply = my_agent.run(task)
    print("\n================ 最终总结结果 ================")
    print(reply)