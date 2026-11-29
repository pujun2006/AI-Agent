import os
from langchain.agents import create_agent
from langchain_community.utilities.graphql import GraphQLAPIWrapper
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()

graphql_wrapper = GraphQLAPIWrapper(
    graphql_endpoint="https://countries.trevorblades.com/graphql",
    custom_headers={},
)

SCHEMA_CONTEXT = """
你正在查询国家信息 GraphQL 接口，请严格依据以下类型与字段编写查询：

type Query {
  country(code: ID!): Country
  countries(filter: CountryFilterInput): [Country!]!
}

type Country {
  code: ID!
  name: String!
  native: String!
  capital: String
  currency: String
  emoji: String!
  continent: Continent!
  languages: [Language!]!
}

type Continent {
  code: ID!
  name: String!
}

type Language {
  code: String
  name: String
  native: String
}

input CountryFilterInput {
  code: StringQueryOperatorInput
  continent: StringQueryOperatorInput
  currency: StringQueryOperatorInput
}

input StringQueryOperatorInput {
  eq: String
  ne: String
  in: [String!]
  nin: [String!]
  regex: String
}
"""


@tool
def execute_graphql_query(query: str) -> str:
    """执行只读 GraphQL 查询并返回 JSON 字符串结果。参数 query 必须是合法的 GraphQL query 语句。"""
    cleaned_query = query.strip()
    if not cleaned_query:
        return "错误：GraphQL 查询语句不能为空。"
    if cleaned_query.lstrip().lower().startswith("mutation"):
        return "错误：当前工具仅支持只读 query 操作，禁止执行 mutation。"
    try:
        return graphql_wrapper.run(cleaned_query)
    except Exception as exc:
        return f"GraphQL 执行失败：{exc}"


def build_graphql_agent(model_name: str = "qwen-plus"):
    """构建使用通义千问（Qwen）执行 GraphQL 查询的 Agent。"""
    api_key = os.getenv("LLM_API_KEY")
    if not api_key:
        raise ValueError("请先设置环境变量 LLM_API_KEY。")

    # 方式一：阿里云百炼 OpenAI 兼容模式（推荐）
    llm = ChatOpenAI(
        model=model_name,
        api_key=api_key,
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        temperature=0,
    )

    # 方式二：若使用原生 ChatTongyi，需先执行 `pip install -U dashscope`，并替换为：
    # from langchain_community.chat_models.tongyi import ChatTongyi
    # llm = ChatTongyi(model=model_name, dashscope_api_key=api_key, temperature=0)

    system_prompt = (
        "你是一个严谨的数据查询助手，擅长将用户的自然语言问题转换为合法的 GraphQL 查询。\n"
        "规则：\n"
        "1. 仅使用 Schema 中存在的类型、字段和参数，只查询回答问题所需的字段。\n"
        "2. 调用 execute_graphql_query 获取结果后，用清晰、准确的中文总结回复。\n"
        "3. 若工具返回错误，请根据报错信息修正查询字段或参数后重试。\n\n"
        f"{SCHEMA_CONTEXT}"
    )

    return create_agent(
        model=llm,
        tools=[execute_graphql_query],
        system_prompt=system_prompt,
    )


def main():
    agent = build_graphql_agent(model_name="qwen-plus")
    user_question = "查询日本（JP）的首都是什么、使用什么货币，以及它的官方/常用语言有哪些？"

    result = agent.invoke(
        {"messages": [{"role": "user", "content": user_question}]}
    )

    final_message = result["messages"][-1]
    print(final_message.content)


if __name__ == "__main__":
    main()