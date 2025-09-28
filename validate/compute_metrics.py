import ast
import asyncio
import json
import time

import math
import pandas as pd

from validate.metrics import ContextRelevancyMetric, ContextPrecisionMetric, GroundednessMetrics, AnswerRelevance


async def process_context_relevance_excel(input_excel: str, output_excel: str, model_name: str):
    """异步处理Excel：读取数据→调用异步compute→生成结果表"""
    df = pd.read_excel(input_excel)
    context_relevancy_metric = ContextRelevancyMetric()
    result_records = []
    idx = 1
    for _, row in df.iterrows():
        print("*" * 50)
        print(f'开始计算第{idx}行的数据')
        # 提取Excel字段（与原逻辑一致）
        category = row.get("类别", "")
        select_category = row.get("选择类别", "")
        question = row.get("问题", "")
        expert_answer = row.get("专家模型给出的包含理论的回答", "")
        retrieved_top5_str = row.get("返回的top_5理论", "")
        history_context = row.get("历史对话记录(不含专家模型包含理论的回答)", "")

        try:
            # 解析Top5理论（与原逻辑一致）
            retrieved_top5 = ast.literal_eval(retrieved_top5_str)
            if not (retrieved_top5 and isinstance(retrieved_top5, list) and all(isinstance(item, dict) for item in retrieved_top5)):
                print(f"理论解析失败，理论内容为{retrieved_top5_str[:50]}")
                continue

            print("top5返回理论解析成功！")
            print("第一条理论内容：", retrieved_top5[0]["theory_content"])

            # 2. 调用异步compute（关键修改：用await执行异步计算）
            context_relevancy_metric.set_inputs(
                history_context=history_context,
                retrieved_top5=retrieved_top5,
                model_name=model_name
            )
            start_time = time.time()
            ctx_result = await context_relevancy_metric.compute()  # 异步调用
            end_time = time.time()

            # 整理结果（与原逻辑一致）
            score = ctx_result["overall"]["average_score"]
            print(f"第{idx}行的context_relevance为{score}")
            print(f"计算第{idx}行的context_relevance花费时间{round(end_time - start_time, 2)}秒")

            each_round_details = ctx_result["each_round_details"]  # 获取每轮详细数据
            consistency_dict = {}  # 存储每轮双模板得分的字典
            consistent_or_not = True  # 默认为一致，后续检查不一致则改为False
            round_score_pairs = []  # 存储每轮的得分组合 (模板1得分, 模板2得分)

            for round_info in each_round_details:
                round_num = round_info["repetition"]  # 轮次编号（1/2/3）
                round_key = f"第{round_num}轮"  # 键：“第一轮”/“第二轮”/“第三轮”

                # 获取当前轮次的两个模板得分
                score1 = round_info['template1_score']

                # 存储得分字符串到一致性分析字典
                score_str = f"模板一得分{score1}"
                consistency_dict[round_key] = score_str

                # 记录当前轮次的得分组合（用于后续对比）
                round_score_pairs.append(score1)

            # 检查所有轮次的得分组合是否完全一致
            if len(round_score_pairs) > 1:  # 至少两轮才需要对比
                first_score = round_score_pairs[0]  # 以第一轮的组合为基准
                for score in round_score_pairs[1:]:
                    if score != first_score:  # 发现不一致的组合
                        consistent_or_not = False
                        break  # 一旦发现不一致，直接跳出循环

            result_records.append({
                "类别": category,
                "选择类别": select_category,
                "问题": question,
                "历史对话": history_context,
                "返回的top_5理论": retrieved_top5_str,
                "context_relevance_score": score,
                "context_relevance_details": json.dumps(
                    ctx_result["each_round_details"],
                    ensure_ascii=False,
                    indent=2
                ),
                "一致性分析记录":json.dumps(
                    consistency_dict,
                    ensure_ascii=False,
                    indent=2
                ),
                "一致性分析结果": consistent_or_not
            })
        except (SyntaxError, ValueError, TypeError) as e:
            print(f"第{idx}行处理失败：{str(e)}")
        finally:
            idx += 1

    # 保存Excel（与原逻辑一致）
    result_df = pd.DataFrame(result_records)
    result_df.to_excel(output_excel, index=False)
    print(f"context_relevance指标计算完成，结果已保存至 {output_excel}")

async def process_context_precision_excel(input_excel: str, output_excel: str, model_name: str):
    """
    专门处理ContextPrecisionMetric指标：读取Excel样本、计算指标、生成含详细结果的新表
    参数:
        input_excel-输入Excel路径
        output_excel-输出Excel路径
    """
    # 读取输入Excel
    df = pd.read_excel(input_excel)
    # 初始化ContextPrecisionMetric指标
    ctx_precision_metric = ContextPrecisionMetric()
    # 存储结果记录
    result_records = []
    idx = 1
    for _, row in df.iterrows():
        print("*" * 50)
        print(f'开始计算第{idx}行的数据')
        # 提取Excel行中各字段
        category = row.get("类别", "")
        select_category = row.get("选择类别", "")
        question = row.get("问题", "")
        expert_answer = row.get("专家模型给出的包含理论的回答", "")
        retrieved_top5_str = row.get("返回的top_5理论", "")
        history_context = row.get("历史对话记录(不含专家模型包含理论的回答)", "")
        # if not retrieved_top5_str:
        #     continue
        # 解析Top5理论（假设为JSON格式字符串）
        try:
            # 用ast.literal_eval()解析Python风格的字符串
            retrieved_top5 = ast.literal_eval(retrieved_top5_str)

            # 验证解析结果是否为list[dict]
            if retrieved_top5 and isinstance(retrieved_top5, list) and all(isinstance(item, dict) for item in retrieved_top5):
                print("top5返回理论解析成功！")
                # 打印第一条理论的内容（验证解析结果）
                print("第一条理论内容：", retrieved_top5[0]["theory_content"])
            else:
                print(f"理论解析失败，理论内容为{retrieved_top5_str[:50]}")
                continue
                raise ValueError(f"理论解析失败，理论内容为{retrieved_top5_str[:50]}")
        except (SyntaxError, ValueError, TypeError) as e:
            print(f"理论解析失败：{str(e)}")
            continue

        # 设置指标输入并执行计算
        ctx_precision_metric.set_inputs(
            history_context=history_context,
            retrieved_top5=retrieved_top5,
            model_name=model_name,
        )
        start_time = time.time()
        ctx_result = await ctx_precision_metric.compute()
        end_time = time.time()
        score = ctx_result["overall"]["average_score"]
        print(f"第{idx}行的context_precision_score为{score}")
        print(f"计算第{idx}行的context_precision_score花费时间{end_time - start_time}")
        # 构造结果记录（映射返回结果到指定列）
        result_records.append({
            "类别": category,
            "选择类别": select_category,
            "问题": question,
            "历史对话内容": history_context,
            "返回的top_5理论": retrieved_top5_str,
            "context_precision_score": score,  # 取三次重复的平均分
            "context_precision_details": json.dumps(
                ctx_result["each_repetition"],
                ensure_ascii=False,
                indent=2  # 格式化JSON便于阅读w
            ),
            "score_comparison": json.dumps(
                ctx_result["score_comparison"],
                ensure_ascii=False,
                indent=2  # 格式化JSON便于阅读
            )
        })
        idx += 1

    # 生成并保存结果Excel
    result_df = pd.DataFrame(result_records)
    result_df.to_excel(output_excel, index=False)
    print(f"Context Precision指标计算完成，结果已保存至 {output_excel}")



async def process_groundedness_excel(input_excel: str, output_excel: str, model_name: str):
    """
    专门处理Grounddedness指标：读取Excel样本、计算指标、生成含详细结果的新表
    参数:
        input_excel-输入Excel路径
        output_excel-输出Excel路径
        model_name-使用的模型名称
    """
    # 读取输入Excel
    df = pd.read_excel(input_excel)
    # 初始化Grounddedness指标
    groundedness_metric = GroundednessMetrics()
    # 存储结果记录
    result_records = []
    idx = 1
    for _, row in df.iterrows():
        print("*" * 50)
        print(f'开始计算第{idx}行的数据')
        # 提取Excel行中各字段
        category = row.get("类别", "")
        select_category = row.get("选择类别", "")
        question = row.get("问题", "")
        retrieved_top5_str = row.get("返回的top_5理论", "")
        qwen2_answer = row.get("qwen2.5-7b返回的替换理论后的回答")
        qwen3_answer = row.get("qwen3-4B回复")
        comparision_llm = row.get("两个通用大模型的效果比较")

        # 验证必要字段
        if not retrieved_top5_str or not qwen2_answer or not qwen3_answer:
            print(f"第{idx}行缺少返回理论或大模型回答，跳过处理")
            idx += 1
            continue
            # 解析Top5理论（与原逻辑一致）
        retrieved_top5 = ast.literal_eval(retrieved_top5_str)
        if not (retrieved_top5 and isinstance(retrieved_top5, list) and all(
                isinstance(item, dict) for item in retrieved_top5)):
            print(f"理论解析失败，理论内容为{retrieved_top5_str[:50]}")
            continue

        print("top5返回理论解析成功！")
        print("第一条理论内容：", retrieved_top5[0]["theory_content"])

        #选择是哪个大模型回答输入参数
        if int(comparision_llm) == 0 or int(comparision_llm) == 1:
            llm_answer = qwen2_answer
        elif int(comparision_llm) == 2:
            llm_answer = qwen3_answer

        # 这边先选择用qwen2的回复来测试指标
        llm_answer = qwen3_answer
        # 设置指标输入并执行计算
        groundedness_metric.set_inputs(
            retrieved_top5=retrieved_top5,
            llm_answer=llm_answer,
            model_name=model_name,
        )
        start_time = time.time()
        grounded_result = await groundedness_metric.compute()
        end_time = time.time()
        score = grounded_result["overall"]["final_verdict"]
        print(f"第{idx}行的groundedness_score为{score}")
        print(f"计算第{idx}行的groundedness_score花费时间{end_time - start_time:.2f}秒")

        # 构造结果记录（映射返回结果到指定列）
        result_records.append({
            "类别": category,
            "选择类别": select_category,
            "问题": question,
            "大模型回答": llm_answer,
            '返回的理论': retrieved_top5_str,
            "groundedness_score": score,  # 取多次评估中最多的得分数
            "groundedness_details": json.dumps(
                grounded_result["each_repetition_detail"],
                ensure_ascii=False,
                indent=2
            ),
            "consistency_analysis": json.dumps(
                grounded_result["overall"]["consistency_analysis"],
                ensure_ascii=False,
                indent=2
            )
        })
        idx += 1

    # 生成并保存结果Excel
    result_df = pd.DataFrame(result_records)
    result_df.to_excel(output_excel, index=False)
    print(f"Grounddedness指标计算完成，结果已保存至 {output_excel}")

async def process_answer_relevance_excel(input_excel: str, output_excel: str, model_name: str):
    """异步处理Excel：读取数据→调用异步compute→生成结果表"""
    df = pd.read_excel(input_excel)
    answer_relevancy_metric = AnswerRelevance()
    result_records = []
    idx = 1
    for _, row in df.iterrows():
        print("*" * 50)
        print(f'开始计算第{idx}行的数据')
        # 提取Excel字段（与原逻辑一致）
        category = row.get("类别", "")
        select_category = row.get("选择类别", "")
        question = row.get("问题", "")
        history_context = row.get("历史对话记录(不含专家模型包含理论的回答)", "")
        qwen2_answer = row.get("qwen2.5-7b返回的替换理论后的回答")
        qwen3_answer = row.get("qwen3-4B回复")
        comparision_llm = row.get("两个通用大模型的效果比较")

        if history_context == "[]" or isinstance(history_context, float) and math.isnan(history_context):
            print(f"第{idx}行缺少历史对话或大模型回答，跳过处理")
            idx += 1
            continue
        if int(comparision_llm) == 0 or int(comparision_llm) == 1:
            llm_answer = qwen2_answer
        elif int(comparision_llm) == 2:
            llm_answer = qwen3_answer

        #这边选择用哪个模型
        llm_answer = qwen3_answer

        try:
            # 解析Top5理论（与原逻辑一致）

            # 2. 调用异步compute（关键修改：用await执行异步计算）
            answer_relevancy_metric.set_inputs(
                history_context=history_context,
                llm_answer=llm_answer,
                model_name=model_name
            )
            start_time = time.time()
            ctx_result = await answer_relevancy_metric.compute()  # 异步调用
            end_time = time.time()

            # 整理结果（与原逻辑一致）
            score = ctx_result["overall"]["final_verdict"]
            print(f"第{idx}行的context_relevance为{score}")
            print(f"计算第{idx}行的context_relevance花费时间{round(end_time - start_time, 2)}秒")

            each_round_details = ctx_result["each_repetition_detail"]  # 获取每轮详细数据


            result_records.append({
                "类别": category,
                "选择类别": select_category,
                "问题": question,
                "历史对话": history_context,
                "大模型回复": llm_answer,
                "context_relevance_score": score,
                "context_relevance_details": json.dumps(
                    each_round_details,
                    ensure_ascii=False,
                    indent=2
                ),
                "consistency_analysis": json.dumps(
                    ctx_result["overall"]["consistency_analysis"],
                    ensure_ascii=False,
                    indent=2
                )
            })
        except (SyntaxError, ValueError, TypeError) as e:
            print(f"第{idx}行处理失败：{str(e)}")
        finally:
            idx += 1

    # 保存Excel（与原逻辑一致）
    result_df = pd.DataFrame(result_records)
    result_df.to_excel(output_excel, index=False)
    print(f"context_relevance指标计算完成，结果已保存至 {output_excel}")


if __name__ == "__main__":
    start_time = time.time()

    ##################### 对context_precision指标进行计算 ################################
    # input_excel = "../history_record/类别与对应问题_with_history_with_top5_version1.xlsx"
    # model_name = 'qwen3-max-preview'
    # output_excel = f"../output/context_precision_metric_to_history_{model_name}_version1.xlsx"
    # #计算并存储context_precision参数
    # asyncio.run(process_context_precision_excel(input_excel, output_excel, model_name))
    # end_time = time.time()
    # print(f"共花费时间{end_time - start_time}")

    #################### 对context_relevance指标进行计算 ############################
    input_excel = "../history_record/类别与对应问题_with_history_with_top5_version1.xlsx"
    model_name = 'qwen3-max-preview'
    output_excel = f"../output/context_relevance_metric_to_history_improve_version3.xlsx"
    # 计算并存储context_precision参数
    asyncio.run(process_context_relevance_excel(input_excel, output_excel, model_name))
    end_time = time.time()
    print(f"共花费时间{end_time - start_time}")

    #################### 对ground指标进行计算 ############################
    # input_excel = "../history_record/类别与对应问题_with_history_with_top5_version1.xlsx"
    # input_excel = "../history_record/类别与对应问题_with_history_with_top5_qwen3-4B.xlsx"
    # model_name = 'qwen3-max-preview'
    # output_excel = f"../output/Groundedness_metric_{model_name}_qwen3-4B_version1.xlsx"
    # # 计算并存储Groundedness参数
    # asyncio.run(process_groundedness_excel(input_excel, output_excel, model_name))
    # end_time = time.time()
    # print(f"共花费时间{end_time - start_time}")

    #################### 对answer_relevancy指标进行计算 ############################
    # input_excel = "../history_record/类别与对应问题_with_history_with_top5_qwen3-4B.xlsx"
    # model_name = 'qwen3-max-preview'
    # output_excel = f"../output/answer_relevance_metric_{model_name}_qwen3-4B_version2.xlsx"
    # # 计算并存储Groundedness参数
    # asyncio.run(process_answer_relevance_excel(input_excel, output_excel, model_name))
    # end_time = time.time()
    # print(f"共花费时间{end_time - start_time}")

