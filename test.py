from ragas import SingleTurnSample
from ragas.metrics import ContextRelevance
from langchain_openai import ChatOpenAI  # 若使用OpenAI模型
from ragas.metrics import answer_relevancy
# from ragas import SingleTurnSample
from ragas.metrics import LLMContextPrecisionWithoutReference
from ragas.metrics import Faithfulness
print(answer_relevancy)
print(ContextRelevance)
# 或其他模型：from langchain_community.chat_models import QianfanChatEndpoint

# # 1. 初始化评估用的LLM（根据实际模型替换）
# # 示例1：使用OpenAI的GPT模型
# llm = ChatOpenAI(
#     model_name="gpt-3.5-turbo",
#     temperature=0,  # 评估任务需确定性输出
#     api_key="your-openai-api-key"  # 替换为实际API密钥
# )
#
# # 示例2：使用阿里云通义千问（需安装依赖：pip install langchain-community qianfan）
# # llm = QianfanChatEndpoint(
# #     model="qwen-plus",
# #     temperature=0,
# #     ak="your-access-key",
# #     sk="your-secret-key"
# # )
#
# # 2. 绑定LLM到context_relevancy指标
# context_relevancy_metric = context_relevancy(llm=llm)
#
# # 3. 准备评估样本（单轮对话场景）
# # 用户输入（上下文的一部分）
# user_input = "如何用心理学理论解释学生因担心考试失败而产生的焦虑？"
# # 系统响应（上下文的另一部分）
# response = "这种焦虑与学生对失败的认知评价有关，可通过认知理论分析。"
# # RAG检索到的内容（待评估的理论）
# retrieved_contexts = [
#     "拉扎勒斯的认知评价理论认为，情绪反应取决于个体对事件的评估（如将考试失败视为威胁）。"
# ]
#
# # 封装为SingleTurnSample
# sample = SingleTurnSample(
#     user_input=user_input,
#     response=response,
#     retrieved_contexts=retrieved_contexts
# )
#
#
# # 4. 计算相关度分数（异步调用）
# async def calculate_relevancy():
#     score = await context_relevancy_metric.single_turn_ascore(sample)
#     return score
#
#
# # 5. 执行并打印结果
# if __name__ == "__main__":
#     import asyncio
#
#     score = asyncio.run(calculate_relevancy())
#     print(f"检索结果与上下文的相关度分数：{score:.2f}")
#     # 输出示例：检索结果与上下文的相关度分数：0.92（表示高度相关）
