import time

import pandas as pd
import json
import requests
from typing import List, Dict, Optional
import ast
import os
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type,retry_if_result
import numpy as np
import asyncio
import aiohttp
from llm.llm import api_key,ali_api_key
# 设置代理（根据你的代理类型选择http或socks5）
# 如果是HTTP代理：
os.environ["HTTP_PROXY"] = "http://192.168.0.126:10809"
os.environ["HTTPS_PROXY"] = "http://192.168.0.126:10809"

# 自定义判断函数：如果返回值是None则触发重试
def is_none(result):
    return result is None

class BaseRAGMetric:
    """RAG评价指标基类，定义所有可能的输入参数"""
    def __init__(self, api_key=""):
        self.api_key = api_key
        # 定义所有可能的输入字段
        self.user_question = None
        self.history_context = None
        self.retrieved_top5 = None  # list[dict]，每个dict含"theory_content"
        self.expert_answer = None
        self.llm_answer = None

    def set_inputs(self, user_question=None, history_context=None, retrieved_top5=None, expert_answer=None, llm_answer=None,model_name=None ):
        """设置指标计算所需的输入参数"""
        self.user_question = user_question
        self.history_context = history_context
        self.retrieved_top5 = retrieved_top5
        self.expert_answer = expert_answer
        self.llm_answer = llm_answer
        self.model_name = model_name

    @retry(
        stop=stop_after_attempt(3),  # 最多重试3次
        wait=wait_exponential(multiplier=1, min=2, max=10),  # 重试间隔：2s → 4s → 8s（指数增长）
        retry=retry_if_exception_type((  # 原异常条件
                    aiohttp.ClientError,
                    asyncio.TimeoutError,
                    ValueError
            )) | retry_if_result(is_none),
        reraise=True  # 重试耗尽后抛出最终异常
    )
    async def call_model(self, prompt):
        """
        模拟调用GPT-5 API（实际需替换为真实接口）
        参数: prompt-发给GPT-5的提示词
        返回: GPT-5的文本响应
        """
        print(f'调用模型{self.model_name}')
        if self.model_name == "gpt-4.1" or self.model_name == "gpt-5":
            try:
                PROXY_URL = "http://192.168.0.126:10809"
                url = "https://api.openai.com/v1/responses"  # gpt-5接口
                headers = {
                    "Content-Type": "application/json",
                    "Authorization": api_key
                }
                payload = {
                        "model": self.model_name,
                        "input": prompt,
                        # "reasoning": {   #gpt5特有参数
                        # "effort": "minimal"
                        # }
                    }
                async with aiohttp.ClientSession() as session:
                    async with session.post(url, json=payload, headers=headers, timeout=30, proxy=PROXY_URL) as response:
                        response.raise_for_status()  # 触发HTTP错误
                        response_data = await response.json()  # 异步解析JSON

                # 解析响应（逻辑与原代码一致）
                for output_item in response_data.get("output", []):
                    if output_item.get("type") == "message":
                        content_list = output_item.get("content", [])
                        if content_list and content_list[0].get("type") == "output_text":
                            return content_list[0].get("text", "").strip()

                # 若未找到有效内容，返回空或抛出异常
                raise ValueError("未从响应中找到有效回答内容")

            except Exception as e:
                print(f"{self.model_name}调用失败: {str(e)}")
                return None
        elif self.model_name == "qwen-plus" or self.model_name == 'qwen3-max-preview':
            try:
                # 配置代理（如果需要）
                PROXY_URL = "http://192.168.0.126:10809"  # 保持与原代码相同的代理配置

                url = "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"

                # 构建请求头
                headers = {
                    "Content-Type": "application/json",
                    "Authorization": ali_api_key  # qwen需要Bearer前缀
                }

                # 构建请求体（符合qwen的消息格式）
                payload = {
                    "model": self.model_name,
                    "messages": [
                        {"role": "user", "content": prompt}
                    ],
                    "extra_body": {"enable_thinking": False}  # qwen3系列需要的参数
                }

                # 异步发送请求
                async with aiohttp.ClientSession() as session:
                    async with session.post(
                            url,
                            json=payload,
                            headers=headers,
                            timeout=30,
                            # proxy=PROXY_URL
                    ) as response:
                        response.raise_for_status()  # 触发HTTP错误
                        response_data = await response.json()  # 异步解析JSON

                # 解析qwen的响应结构
                if response_data.get("choices"):
                    for choice in response_data["choices"]:
                        if choice.get("message") and choice["message"].get("content"):
                            return choice["message"]["content"].strip()

                # 若未找到有效内容，抛出异常
                raise ValueError("未从响应中找到有效回答内容")

            except Exception as e:
                print(f"{self.model_name}调用失败: {str(e)}")
                return None



class ContextPrecisionMetric(BaseRAGMetric):
    """
    Context Precision指标：评估检索结果中相关内容的排序优先级
    计算方式：通过GPT-5判断Top5每条理论与专家回答的相关性（0/1），再代入公式计算
    """

    def __init__(self):
        super().__init__()
        self.repetitions = 3  # 重复执行3次以验证一致性
        self.relevance_judgments = []  # 保存每次重复的中间判定结果

    def _build_prompt(self, theory_content, history_context):
        """生成让GPT-5判断相关性的提示词（保持不变）"""
        #这里的提示词还没有加入角色定位，相关性定义也还没有很具体，例子也不是很适配心理学，先测完一轮，之后可以再调整
        return f"""
            任务：判断RAG返回的理论内容与历史对话是否相关。
            
            相关性定义：理论内容（如埃里克森心理社会发展理论、皮亚杰认知发展理论等），与历史对话中明确提及的孩子面临的核心问题（如缺乏自信、厌学、注意力不集中等）之间，在 “问题归因匹配度”“场景适配性”“解释深度” 三个维度上的契合程度。核心判断逻辑为：理论能否精准指向对话中孩子问题的根源，能否覆盖问题发生的具体场景，能否为问题的成因提供科学、具体的解释，而非泛泛的理论套用。
            
            输入内容：
            理论内容：{theory_content}
            历史对话：{history_context}
            
            输出要求：
            1. 必须返回JSON格式，包含两个字段：
               - "reason"：用文字说明判定理由（为什么相关或不相关）
               - "verdict"：用数字1表示相关，0表示不相关
            2. 不得添加任何额外内容，仅返回JSON字符串。
            
            示例 1：
            输入：
            理论内容：埃里克森心理社会发展理论指出，6-12 岁（学龄期）孩子的核心发展任务是 “勤奋对自卑”，若孩子在学习、生活中缺乏自主尝试机会或常被否定，易产生自卑心理，表现为不敢主动表达意见、害怕出错。
            历史对话：["用户：我家孩子今年 8 岁，在学校不敢举手发言，在家问他想法也总是低头不说话，总说‘我说的不对’。", "模型：孩子是否在表达后被否定过？用户：之前他说想自己安排作业顺序，我觉得不合理就驳回了，之后他就很少说了。"]
            
            输出：
            {{"reason":"理论内容（埃里克森学龄期‘勤奋对自卑’理论）与历史对话中孩子‘8 岁、不敢主动表达、怕自己说的不对’的核心问题高度契合：从归因匹配度看，理论指出‘常被否定易导致自卑’，与对话中‘孩子提建议被驳回’的经历一致；从场景适配性看，理论适用 6-12 岁，与孩子 8 岁年龄匹配；能解释孩子问题的根源，属于相关内容。","verdict":1}}
            
            示例 2：
            输入：
            理论内容：皮亚杰认知发展理论提出，2-7 岁（前运算阶段）孩子的思维具有 “自我中心性”，难以从他人视角理解问题，且对抽象概念理解能力弱，需借助具象事物学习。
            历史对话：["用户：我家 10 岁孩子写作业总拖延，明明 1 小时能完成的，非要磨到半夜，问他就说‘不想写’，没有其他理由。", "模型：孩子对作业内容是否感兴趣？用户：他说作业不难，就是不想动手。"]
            
            输出：
            {{"reason":"理论内容（皮亚杰前运算阶段理论）与历史对话中孩子的问题无关联：从场景适配性看，理论适用 2-7 岁，与孩子 10 岁年龄不符；从问题归因看，理论聚焦 “思维自我中心、抽象理解弱”，而对话中孩子问题是 “作业拖延、主观不想写”，二者无契合点，属于不相关内容。","verdict":0}}
            
            示例 3：
            输入：
            理论内容：班杜拉社会学习理论认为，孩子的行为会通过观察他人（如父母、同伴）的示范而习得，若父母常表现出 “逃避困难” 的行为，孩子可能模仿并在学习中出现 “怕难、不愿尝试” 的表现。
            历史对话：["用户：我家孩子上小学三年级，遇到稍微难一点的数学题就扔笔，说‘我不会’，怎么鼓励都不愿意再试。", "模型：您平时遇到困难会怎么处理？用户：我有时候工作累了，遇到复杂的报表也会先放一放，可能孩子看到了。"]
            
            输出：
            {{"reason":"理论内容（班杜拉社会学习理论）与历史对话中孩子的问题高度相关：从归因匹配度看，理论指出‘孩子会模仿父母逃避困难的行为’，与对话中‘父母放一放复杂工作、孩子遇难题扔笔’的关联一致；从解释深度看，理论能科学解释孩子‘怕难不愿尝试’的成因，场景（家庭观察学习）也适配，属于相关内容。","verdict":1}}
        """

    async def _process_single_theory(self, rank: int, theory_dict: Dict, history_context: str, current_rep: int) -> Dict:
        """【异步】处理单个理论的相关性判定（逻辑与原代码一致，仅改为async）"""
        theory = theory_dict.get("theory_content", "").strip()
        prompt = self._build_prompt(theory, history_context)
        response = await self.call_model(prompt)  # 异步调用API

        # 以下异常处理和解析逻辑与原代码完全一致
        try:
            if not response:
                raise ValueError(
                    f"【重复轮次{current_rep} | Top{rank}理论】大模型未返回任何内容！"
                    f"\n理论内容：{theory[:100]}..."
                )

            try:
                response_json = json.loads(response)
            except json.JSONDecodeError as e:
                raise ValueError(
                    f"【重复轮次{current_rep} | Top{rank}理论】大模型输出非标准JSON！"
                    f"\n错误原因：{str(e)}"
                ) from e

            required_fields = ["reason", "verdict"]
            missing_fields = [f for f in required_fields if f not in response_json]
            if missing_fields:
                raise ValueError(
                    f"【重复轮次{current_rep} | Top{rank}理论】大模型输出缺少字段：{missing_fields}！"
                )

            reason = response_json["reason"].strip()
            if not reason:
                raise ValueError(
                    f"【重复轮次{current_rep} | Top{rank}理论】大模型返回的reason为空！"
                )

            raw_verdict = response_json["verdict"]
            if isinstance(raw_verdict, str):
                if not raw_verdict.isdigit():
                    raise ValueError(
                        f"【重复轮次{current_rep} | Top{rank}理论】verdict是字符串但非数字！"
                    )
                verdict = int(raw_verdict)
            elif isinstance(raw_verdict, int):
                verdict = raw_verdict
            else:
                raise ValueError(
                    f"【重复轮次{current_rep} | Top{rank}理论】verdict类型错误！"
                )

            if verdict not in (0, 1):
                raise ValueError(
                    f"【重复轮次{current_rep} | Top{rank}理论】verdict值无效（必须是0或1）！"
                )

            return {
                "rank": rank,
                "theory_content": theory,
                "reason": reason,
                "verdict": verdict,
                "repetition": current_rep
            }

        except Exception as e:
            raise ValueError(f"处理失败：{str(e)}") from e


    async def _single_repetition_task(self, rep_num: int) -> Dict:
        """单轮计算的完整逻辑，作为独立任务并行执行"""
        start_time = time.time()

        # 对当前轮次，并行处理所有理论
        tasks = [
            self._process_single_theory(
                rank=rank,
                theory_dict=theory_dict,
                history_context=self.history_context,
                current_rep=rep_num  # 传入当前轮次编号
            )
            for rank, theory_dict in enumerate(self.retrieved_top5, 1)
        ]
        rep_judgments = await asyncio.gather(*tasks)
        rep_judgments.sort(key=lambda x: x["rank"])  # 按rank排序

        # 计算本轮分数（与原有逻辑一致）
        verdicts = [res["verdict"] for res in rep_judgments]
        denominator = sum(verdicts) + 1e-10
        numerator = sum(
            [(sum(verdicts[:i + 1]) / (i + 1)) * verdicts[i] for i in range(len(verdicts))]
        )
        score = numerator / denominator

        if np.isnan(score):
            raise ValueError(f"第{rep_num}轮分数计算异常")

        end_time = time.time()
        print(f"第{rep_num}轮计算完成，耗时：{round(end_time - start_time, 2)}秒")

        return {
            "repetition": rep_num,
            "score": round(score, 4),
            "weighted_sum": round(numerator, 4),
            "total_relevant_items": denominator,
            "judgments": rep_judgments,
            "time_cost": round(end_time - start_time, 2)
        }

    async def compute(self) -> Dict:
        """核心优化：三轮计算并行执行"""
        if not self.retrieved_top5 or not self.history_context:
            raise ValueError("需先设置retrieved_top5和history_context")

        # 核心改动：创建3个并行任务（每轮一个任务）
        repetition_tasks = [
            self._single_repetition_task(rep_num=rep + 1)  # 轮次编号1-3
            for rep in range(self.repetitions)
        ]

        # 并行执行三轮计算（替代原有的for循环串行）
        all_repetition_results = await asyncio.gather(*repetition_tasks)
        # 按轮次编号排序（确保结果顺序正确）
        all_repetition_results.sort(key=lambda x: x["repetition"])

        # 后续分数整理逻辑与原有一致（从三轮结果中提取数据）
        all_round_scores = [rep["score"] for rep in all_repetition_results]
        score_comparison_result = {
            "all_round_scores": all_round_scores,
            "are_all_scores_same": len(set(all_round_scores)) == 1,
            "score_diff_details": {}
        }

        if not score_comparison_result["are_all_scores_same"]:
            max_score = max(all_round_scores)
            min_score = min(all_round_scores)
            max_diff = round(max_score - min_score, 4)
            score_to_rounds = {}
            for idx, s in enumerate(all_round_scores, 1):
                score_to_rounds.setdefault(s, []).append(idx)
            score_comparison_result["score_diff_details"] = {
                "max_score_diff": max_diff,
                "max_score": max_score,
                "min_score": min_score,
                "rounds_by_score": score_to_rounds
            }
        else:
            score_comparison_result["score_diff_details"] = "所有轮次分数完全相同，无差异"

        avg_score = round(sum(all_round_scores) / len(all_round_scores), 4) if all_round_scores else 0.0
        overall_total_relevant = sum(rep["total_relevant_items"] for rep in all_repetition_results)

        return {
            "metric_name": "context_precision",
            "overall": {
                "average_score": avg_score,
                "total_repetitions": self.repetitions,
                "total_relevant_items_across_repetitions": overall_total_relevant
            },
            "each_repetition": all_repetition_results,
            "score_comparison": score_comparison_result
        }


class ContextRelevancyMetric(BaseRAGMetric):
    """
    Context Relevancy指标（异步并行版）：
    1. 3轮计算并行执行；
    2. 每轮内的双模板调用（模板1/模板2）并行执行；
    3. 复用父类异步call_model5及重试机制。
    """

    def __init__(self):
        super().__init__()
        self.repetitions = 3  # 固定3轮重复（并行执行）
        self.relevance_scores = []  # 保存所有轮次详细结果

    def _build_prompt(self, theory_content, history_context, template_num):
        """生成双模板提示词，评估心理学理论与对话中单一人群问题的关联度"""
        template_1 = f"""### 指令
                你是一名家庭家庭心理顾问，职责是评估“心理学理论（Theory）”与“用户对话记录（History）”中核心问题的关联度得分及原因。
                任务：先识别对话中用户关注的核心人群（孩子或家长自身），再从问题表现、核心困扰、行为特征、情绪反应等维度，判断理论是否能解释该人群的问题，仅依赖提供的理论和对话内容，不使用额外知识。
                评分规则：
                0. 理论与对话中核心人群的问题无任何关联→输出0；
                0.5. 理论与核心人群的部分问题有关联（能解释个别方面）→输出0.5；
                1. 理论与核心人群的核心问题高度关联（能解释主要困扰和关键表现）→输出1。

                ### 心理学理论：{theory_content}
                ### 用户对话记录（含核心问题描述）：
                {history_context}  

                ### 输出要求：
                1. 只返回纯JSON内容，不添加任何额外文本（包括但不限于解释、说明、格式标记、注释等）。
                2. JSON结构强制要求：
                   - 仅包含两个字段："score"和"reason"
                   - "score"的值必须是数字类型（0、0.5或1，不可用引号包裹）
                   - "reason"的值必须是字符串类型（用双引号包裹）
                3. 严格检查JSON语法：确保双引号使用正确、所有括号成对闭合、逗号分隔符位置正确，避免特殊字符导致格式错误。
                4. 不符合上述要求的输出将被系统直接拒绝，请务必确保格式正确。
                """

        template_2 = f"""作为亲子心理评估专家，我的任务是基于“心理学理论（Theory）”与“用户对话记录（History）”，
                先明确对话中用户聚焦的对象（孩子或家长自身），再从问题本质、核心诉求、行为模式、情绪表现等维度，
                判断理论对该对象问题的解释力并说明原因。
                评估规则：
                - 无关联：理论无法解释对话中核心对象（孩子或家长）的问题→得分0；
                - 部分关联：理论能解释核心对象的部分问题表现→得分0.5；
                - 高度关联：理论能有效解释核心对象的核心问题及关键特征→得分1；
                仅用提供的理论和对话记录进行评估，不依赖其他知识。

                ### 心理学理论：{theory_content}
                ### 用户对话记录（含核心问题描述）：
                {history_context}  

                ### 输出要求：
                1. 仅返回JSON对象，不包含任何多余内容（无解释、无说明、无格式标记如```json等）。
                2. JSON必须包含且仅包含两个字段：
                   - "score"：值为0、0.5或1（数字类型，不可为字符串）；
                   - "reason"：字符串类型，简要说明判断依据（需包含核心人群识别、理论与问题的匹配维度分析）；
                3. 确保JSON格式完全正确：使用双引号、逗号分隔正确、括号闭合，避免任何语法错误。
                4. 若输出不符合上述要求，将被视为无效结果。
                """

        return template_1 if template_num == 1 else template_2


    def _average_two_scores(self, score1, score2):
        """双模板得分融合（同步数值计算，无需修改）"""
        valid_scores = [s for s in [score1, score2] if not np.isnan(s)]
        if len(valid_scores) == 2:
            return round((valid_scores[0] + valid_scores[1]) / 2, 4)
        elif len(valid_scores) == 1:
            return valid_scores[0]
        else:
            return np.nan

    async def _parse_score(self, response: str, template_num: int, rep_num: int) -> int:
        """异步解析API响应为得分（封装解析逻辑，便于复用和异常处理）"""
        try:
            if not response:
                raise ValueError(f"模板{template_num}未返回内容")

            resp_json = json.loads(response)
            if "score" not in resp_json:
                raise ValueError(f"模板{template_num}响应缺少'score'字段")

            score = resp_json["score"]
            if score not in (0, 0.5, 1):
                raise ValueError(f"模板{template_num}得分无效（需0/1/0.5），实际为{score}")

            # 2. 新增：校验并提取reason字段
            if "reason" not in resp_json:
                raise ValueError(f"模板{template_num}响应缺少'reason'字段")
            reason = resp_json["reason"].strip()
            if not reason:
                raise ValueError(f"模板{template_num}的reason为空字符串")

            # 3. 返回score和reason的字典（替代原有仅返回score）
            return {"score": score,"reason": reason}
        except Exception as e:
            print(response)
            raise ValueError(f"第{rep_num}轮模板{template_num}解析失败：{str(e)}") from e

    async def _single_round_task(self, rep_num: int, first_theory: str, theory_abbr: str) -> Dict:
        """
        单轮计算异步任务：
        1. 并行调用双模板API；
        2. 解析得分并融合；
        3. 返回该轮完整记录。
        """
        rep_start = time.time()
        # 1. 生成双模板提示词
        prompt1 = self._build_prompt(first_theory, self.history_context, template_num=1)
        prompt2 = self._build_prompt(first_theory, self.history_context, template_num=2)

        # 2. 并行调用双模板API（关键优化：避免串行等待两个API）
        resp1, resp2 = await asyncio.gather(
            self.call_model(prompt1),  # 异步调用模板1
            self.call_model(prompt2)  # 异步调用模板2
        )

        # 3. 解析双模板得分
        result1 = await self._parse_score(resp1, template_num=1, rep_num=rep_num)  # 含score1+reason1
        result2 = await self._parse_score(resp2, template_num=2, rep_num=rep_num)  # 含score2+reason2
        score1, reason1 = result1["score"], result1["reason"]
        score2, reason2 = result2["score"], result2["reason"]

        # 4. 融合得分并生成轮次记录
        rep_final_score = self._average_two_scores(score1, score2)
        time_cost = round(time.time() - rep_start, 2)
        print(f"第{rep_num}轮计算完成，耗时：{time_cost}秒")

        # 5. 【关键修改】返回的轮次记录中新增template1_reason和template2_reason
        return {
            "repetition": rep_num,
            "template1_score": score1,
            "template1_reason": reason1,  # 新增：模板1的reason
            "template2_score": score2,
            "template2_reason": reason2,  # 新增：模板2的reason
            "round_final_score": rep_final_score,
            "theory_content_abbr": theory_abbr,
            "history_context_abbr": self.history_context[:100] + "..." if len(
                self.history_context) > 100 else self.history_context,
            "time_cost": time_cost
        }

    async def compute(self) -> Dict:
        """
        核心异步计算逻辑（全并行优化）：
        1. 基础校验；
        2. 生成3轮并行任务；
        3. 收集结果并整理。
        """
        # 1. 基础校验（与原逻辑一致）
        if not self.retrieved_top5 or not self.history_context:
            raise ValueError("必须先设置retrieved_top5和history_context")

        first_theory = self.retrieved_top5[0].get("theory_content", "").strip()
        if not first_theory:
            raise ValueError("Top5第一条理论内容为空，无法评估")
        theory_abbr = first_theory[:100] + "..." if len(first_theory) > 100 else first_theory

        # 2. 生成3轮并行任务（关键优化：3轮同时执行，替代串行循环）
        round_tasks = [
            self._single_round_task(
                rep_num=rep + 1,  # 轮次编号1-3
                first_theory=first_theory,
                theory_abbr=theory_abbr
            )
            for rep in range(self.repetitions)
        ]

        # 3. 并行执行所有轮次（等待所有轮次完成）
        all_repetition_records = await asyncio.gather(*round_tasks)
        # 按轮次编号排序（确保结果顺序一致，并行执行后顺序可能乱）
        all_repetition_records.sort(key=lambda x: x["repetition"])

        # 4. 计算最终平均分（与原逻辑一致）
        valid_round_scores = [rec["round_final_score"] for rec in all_repetition_records if
                              not np.isnan(rec["round_final_score"])]
        final_avg_score = round(sum(valid_round_scores) / len(valid_round_scores), 4) if valid_round_scores else np.nan

        self.relevance_scores = all_repetition_records
        return {
            "metric_name": "context_relevancy",
            "overall": {
                "average_score": final_avg_score,
                "total_repetitions": self.repetitions,
                "valid_round_count": len(valid_round_scores),
                "invalid_round_count": self.repetitions - len(valid_round_scores)
            },
            "each_round_details": all_repetition_records
        }


# async def process_context_relevance_excel(input_excel: str, output_excel: str, model_name: str):
#     """异步处理Excel：读取数据→调用异步compute→生成结果表"""
#     df = pd.read_excel(input_excel)
#     context_relevancy_metric = ContextRelevancyMetric()
#     result_records = []
#     idx = 1
#     context_relevancy_metric.set_inputs(
#         model_name = model_name
#     )
#     for _, row in df.iterrows():
#         print("*" * 50)
#         print(f'开始计算第{idx}行的数据')
#         # 提取Excel字段（与原逻辑一致）
#         category = row.get("类别", "")
#         select_category = row.get("选择类别", "")
#         question = row.get("问题", "")
#         expert_answer = row.get("专家模型给出的包含理论的回答", "")
#         retrieved_top5_str = row.get("返回的top_5理论", "")
#         history_context = row.get("历史对话记录(不含专家模型包含理论的回答)", "")
#
#         try:
#             # 解析Top5理论（与原逻辑一致）
#             retrieved_top5 = ast.literal_eval(retrieved_top5_str)
#             if not (retrieved_top5 and isinstance(retrieved_top5, list) and all(isinstance(item, dict) for item in retrieved_top5)):
#                 print(f"理论解析失败，理论内容为{retrieved_top5_str[:50]}")
#                 continue
#
#             print("top5返回理论解析成功！")
#             print("第一条理论内容：", retrieved_top5[0]["theory_content"])
#
#             # 2. 调用异步compute（关键修改：用await执行异步计算）
#             context_relevancy_metric.set_inputs(
#                 history_context=history_context,
#                 retrieved_top5=retrieved_top5
#             )
#             start_time = time.time()
#             ctx_result = await context_relevancy_metric.compute()  # 异步调用
#             end_time = time.time()
#
#             # 整理结果（与原逻辑一致）
#             score = ctx_result["overall"]["average_score"]
#             print(f"第{idx}行的context_relevance为{score}")
#             print(f"计算第{idx}行的context_relevance花费时间{round(end_time - start_time, 2)}秒")
#
#             each_round_details = ctx_result["each_round_details"]  # 获取每轮详细数据
#             consistency_dict = {}  # 存储每轮双模板得分的字典
#             consistent_or_not = True  # 默认为一致，后续检查不一致则改为False
#             round_score_pairs = []  # 存储每轮的得分组合 (模板1得分, 模板2得分)
#
#             for round_info in each_round_details:
#                 round_num = round_info["repetition"]  # 轮次编号（1/2/3）
#                 round_key = f"第{round_num}轮"  # 键：“第一轮”/“第二轮”/“第三轮”
#
#                 # 获取当前轮次的两个模板得分
#                 score1 = round_info['template1_score']
#                 score2 = round_info['template2_score']
#
#                 # 存储得分字符串到一致性分析字典
#                 score_str = f"模板一得分{score1}，模板二得分{score2}"
#                 consistency_dict[round_key] = score_str
#
#                 # 记录当前轮次的得分组合（用于后续对比）
#                 round_score_pairs.append((score1, score2))
#
#             # 检查所有轮次的得分组合是否完全一致
#             if len(round_score_pairs) > 1:  # 至少两轮才需要对比
#                 first_pair = round_score_pairs[0]  # 以第一轮的组合为基准
#                 for pair in round_score_pairs[1:]:
#                     if pair != first_pair:  # 发现不一致的组合
#                         consistent_or_not = False
#                         break  # 一旦发现不一致，直接跳出循环
#
#             result_records.append({
#                 "类别": category,
#                 "选择类别": select_category,
#                 "问题": question,
#                 "历史对话": history_context,
#                 "返回的top_5理论": retrieved_top5_str,
#                 "context_relevance_score": score,
#                 "context_relevance_details": json.dumps(
#                     ctx_result["each_round_details"],
#                     ensure_ascii=False,
#                     indent=2
#                 ),
#                 "一致性分析记录":json.dumps(
#                     consistency_dict,
#                     ensure_ascii=False,
#                     indent=2
#                 ),
#                 "一致性分析结果": consistent_or_not
#             })
#         except (SyntaxError, ValueError, TypeError) as e:
#             print(f"第{idx}行处理失败：{str(e)}")
#         finally:
#             idx += 1
#
#     # 保存Excel（与原逻辑一致）
#     result_df = pd.DataFrame(result_records)
#     result_df.to_excel(output_excel, index=False)
#     print(f"context_relevance指标计算完成，结果已保存至 {output_excel}")
#
# async def process_context_precision_excel(input_excel: str, output_excel: str):
#     """
#     专门处理ContextPrecisionMetric指标：读取Excel样本、计算指标、生成含详细结果的新表
#     参数:
#         input_excel-输入Excel路径
#         output_excel-输出Excel路径
#     """
#     # 读取输入Excel
#     df = pd.read_excel(input_excel)
#     # 初始化ContextPrecisionMetric指标
#     ctx_precision_metric = ContextPrecisionMetric()
#     # 存储结果记录
#     result_records = []
#     idx = 1
#     for _, row in df.iterrows():
#         print("*" * 50)
#         print(f'开始计算第{idx}行的数据')
#         # 提取Excel行中各字段
#         category = row.get("类别", "")
#         select_category = row.get("选择类别", "")
#         question = row.get("问题", "")
#         expert_answer = row.get("专家模型给出的包含理论的回答", "")
#         retrieved_top5_str = row.get("返回的top_5理论", "")
#         history_context = row.get("历史对话记录(不含专家模型包含理论的回答)", "")
#         # if not retrieved_top5_str:
#         #     continue
#         # 解析Top5理论（假设为JSON格式字符串）
#         try:
#             # 用ast.literal_eval()解析Python风格的字符串
#             retrieved_top5 = ast.literal_eval(retrieved_top5_str)
#
#             # 验证解析结果是否为list[dict]
#             if retrieved_top5 and isinstance(retrieved_top5, list) and all(isinstance(item, dict) for item in retrieved_top5):
#                 print("top5返回理论解析成功！")
#                 # 打印第一条理论的内容（验证解析结果）
#                 print("第一条理论内容：", retrieved_top5[0]["theory_content"])
#             else:
#                 print(f"理论解析失败，理论内容为{retrieved_top5_str[:50]}")
#                 continue
#                 raise ValueError(f"理论解析失败，理论内容为{retrieved_top5_str[:50]}")
#         except (SyntaxError, ValueError, TypeError) as e:
#             print(f"理论解析失败：{str(e)}")
#             continue
#
#         # 设置指标输入并执行计算
#         ctx_precision_metric.set_inputs(
#             history_context=history_context,
#             retrieved_top5=retrieved_top5
#         )
#         start_time = time.time()
#         ctx_result = await ctx_precision_metric.compute()
#         end_time = time.time()
#         score = ctx_result["overall"]["average_score"]
#         print(f"第{idx}行的context_precision_score为{score}")
#         print(f"计算第{idx}行的context_precision_score花费时间{end_time - start_time}")
#         # 构造结果记录（映射返回结果到指定列）
#         result_records.append({
#             "类别": category,
#             "选择类别": select_category,
#             "问题": question,
#             "历史对话内容": history_context,
#             "返回的top_5理论": retrieved_top5_str,
#             "context_precision_score": score,  # 取三次重复的平均分
#             "context_precision_details": json.dumps(
#                 ctx_result["each_repetition"],
#                 ensure_ascii=False,
#                 indent=2  # 格式化JSON便于阅读w
#             ),
#             "score_comparison": json.dumps(
#                 ctx_result["score_comparison"],
#                 ensure_ascii=False,
#                 indent=2  # 格式化JSON便于阅读
#             )
#         })
#         idx += 1
#
#     # 生成并保存结果Excel
#     result_df = pd.DataFrame(result_records)
#     result_df.to_excel(output_excel, index=False)
#     print(f"Context Precision指标计算完成，结果已保存至 {output_excel}")
#
# if __name__ == "__main__":
#     start_time = time.time()
#
#     # input_excel = "../history_record/类别与对应问题_with_history_with_top5_version1.xlsx"
#     # output_excel = "../output/context_precision_metric_to_history.xlsx"
#     # #计算并存储context_precision参数
#     # asyncio.run(process_context_precision_excel(input_excel, output_excel))
#     # end_time = time.time()
#     # print(f"共花费时间{end_time - start_time}")
#     input_excel = "../history_record/类别与对应问题_with_history_with_top5_version1.xlsx"
#     model_name = 'qwen3-max-preview'
#     output_excel = f"../output/context_relevance_metric_to_history_{model_name}.xlsx"
#     # 计算并存储context_precision参数
#     asyncio.run(process_context_relevance_excel(input_excel, output_excel, model_name))
#     end_time = time.time()
#     print(f"共花费时间{end_time - start_time}")