import time

import requests
from langchain.prompts import ChatPromptTemplate
from langchain.schema import BaseMessage, HumanMessage, SystemMessage
from typing import List, Dict, Optional

from numpy.lib.tests.test_format import endian


# -------------- 1. 定义模型配置与自定义LLM类 --------------
class CustomLLM:
    """自定义LLM类，用于调用本地部署的大模型API"""

    def __init__(self, api_url: str, model_name='model'):
        self.api_url = api_url
        self.model_name = model_name

    def __call__(self, messages: List[Dict[str, str]], **kwargs) -> str:
        """
        调用API获取模型响应
        :param messages: 包含user和system的提示词
        :param kwargs: 模型参数（temperature, top_p，_top_k）
        :return: 模型返回的文本内容
        """
        # 构建API请求参数
        payload = {
            "model": self.model_name,
            "stop": ["<|endoftext|>", "<|im_end|>"],
            "stream": "false",
            "messages": messages,
            **kwargs
        }

        headers = {"Content-Type": "application/json"}
        try:
            response = requests.post(
                self.api_url,
                headers=headers,
                json=payload,
                timeout=50
            )
            response.raise_for_status()  # 抛出HTTP错误
            return response.json()["choices"][0]["message"]["content"]
        except Exception as e:
            return f"API调用失败: {str(e)}"


#定义提示词模板
prompt_template = ChatPromptTemplate.from_messages([
    (
        "user",
        """###背景###
你是一位经验丰富的心理教育内容编辑助手。
提供的###数据###包含两部分，第一部分是心理教育咨询专家针对老师或者家长用户给出的一轮回复[expert_response]，其中含有1至2句理论陈述。第二部分内容是一段信息[theory_info]，包含理论提出者[theorist]、理论名称[theory_name]和理论内容[theory_content]三部分。

###目标###
你的任务是利用提供的[theory_info]来替换[expert_response]中现有的理论内容，同时保持原有的语境和语气不变，生成一个整合了新理论内容的答复。

###数据###
[expert_response]:{expert_response}
[theory_info]:
    [theorist]:{theorist}；
    [theory_name]:{theory_name}；
    [theory_content]:{theory_content}

###处理步骤###
步骤1：解析[expert_response]中理论信息：
     - 仔细阅读并识别出[expert_response]中引用的理论信息，提取其中的理论提出者、理论名称、理论介绍及其与实际情况的应用等内容。

步骤2：使用[theory_info]替换[expert_response]中的理论信息：
     - 根据步骤1中识别出的理论信息，使用[theory_info]中的对应内容逐一替换原有理论信息。
     - 确保替换后的新内容与原始[expert_response]包含相同的理论成分（如均有理论家的名字等）。

步骤3：最终结果优化：
     - 对替换后的文本进行润色，特别是理论与实际结合部分，应使用[theory_info]中的信息进行合理的调整。
     - 对于[expert_response]中不涉及引用理论的部分，比如情感抚慰类描述，或者对话逻辑引导性语句，尽量保持原样不做修改。
     - 确保替换后的整体内容逻辑清晰且表达自然。

###输出格式###
result：{{替换后的文本}}

###要求###
    - 请务必遵循上述处理步骤，逐项完成直至获得最终的文本替换结果。
     - 请你严格按照###输出格式###进行输入。
    """
    )
])


# -------------- 3. 核心处理函数 --------------
def process_with_langchain(
        expert_response: str,
        theorist: str,
        theory_name: str,
        theory_content: str
) -> Dict[str, str]:
    """
    使用LangChain模板填充变量，并调用双模型API
    :param expert_response: 专家原始回复
    :param theorist: 新理论提出者
    :param theory_name: 新理论名称
    :param theory_content: 新理论内容
    :return: 双模型的处理结果
    """
    # 模型配置（API地址与模型名）
    models = {
        "qwen2.5-7b": CustomLLM(
            api_url="http://192.168.0.133:7020/v1/chat/completions",
        ),
        "qwen3-4b-thinking-2507": CustomLLM(
            api_url="http://192.168.0.133:7010/v1/chat/completions",
        )
    }

    # 1. 用LangChain模板填充变量
    filled_prompt = prompt_template.format_messages(
        expert_response=expert_response,
        theorist=theorist,
        theory_name=theory_name,
        theory_content=theory_content,
        theory_info=f"[theorist]:{theorist}；[theory_name]:{theory_name}；[theory_content]:{theory_content}"
    )
    # 转换为API所需的消息格式（List[Dict]）
    messages = [{"role": "user", "content": m.content} for m in filled_prompt]
    # 2. 为每个模型添加system prompt
    system_message = {
        "role": "system",
        "content": "你是一名儿童心理教育咨询专家，擅长结合理论调整回复内容，面对妥协型家长时保持平和语气。"
    }
    messages_with_system = [system_message] + messages

    # 3. 调用双模型并返回结果
    results = {}
    for model_name, llm in models.items():
        # 模型参数（后续可能要调整）
        model_kwargs = {
            "temperature": 0.6,
            "top_p": 0.95,
            "top_k": 20
        }
        start_time = time.time()
        results[model_name] = llm(messages_with_system, **model_kwargs)
        end_time = time.time()

        print(f"请求{model_name}花费了{end_time - start_time}s")
    return results


# -------------- 4. 使用示例 --------------
if __name__ == "__main__":
    # 用户输入的变量（实际使用时替换为真实内容）
    user_vars = {
        "expert_response": "理解了，孩子零食摄入过多确实会影响正餐时的食欲。根据皮亚杰的认知发展理论，孩子在具体运算阶段（7-11岁）对因果关系的理解逐渐增强，这有助于我们设计有针对性的干预措施。接下来，我会给您一些具体的建议来改善这种情况：限制零食时间：您可以明确告诉孩子，每天只能在特定时间段吃零食，例如下午3点到4点之间，并且每次只允许吃一小份。这样可以避免零食占据正餐前的胃容量。您可以说：“宝贝，从今天起，我们每天下午4点之后才能吃零食，好吗？”增加正餐的吸引力：通过变换菜式和装饰来吸引孩子的注意，例如制作有趣的摆盘或者让孩子自己选择晚餐中的一个菜品。您可以说：“今晚我们一起做你喜欢的意大利面，你觉得加点什么酱料比较好呢？”建立固定的用餐时间：每天在固定的时间段内进餐，可以帮助孩子形成规律的饮食习惯，提高正餐时的食欲。您可以说：“宝贝，我们每天晚饭时间都定在6点，好吗？这样我们可以一起享受美味的食物。”您觉得这些建议可行吗？或者您有其他想法吗？",
        "theorist": "皮亚杰",
        "theory_name": "认知发展理论",
        "theory_content": "感知运动阶段理论认为，这是因为孩子正处于感知运动阶段，甜食的口感和味道能给孩子带来直接的刺激和满足感。"
    }


    # 执行处理流程
    outputs = process_with_langchain(**user_vars)

    # 打印结果
    print("=== 模型处理结果 ===")
    for model, result in outputs.items():
        print(f"\n【{model}】：")
        print(result)