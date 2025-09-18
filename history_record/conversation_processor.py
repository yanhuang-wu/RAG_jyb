import pandas as pd
import json
import os
from typing import List, Dict, Optional
import Levenshtein

def calculate_similarity(str1: str, str2: str) -> float:
    """
    计算两个字符串的相似度（0-1之间）
    使用Levenshtein距离算法，相似度 = 1 - 编辑距离 / 最长字符串长度
    """
    if not str1 or not str2:
        return 0.0

    # 计算编辑距离
    distance = Levenshtein.distance(str1, str2)
    # 计算最长字符串长度
    max_length = max(len(str1), len(str2))
    # 计算相似度（1 - 距离/最长长度）
    return 1 - (distance / max_length)

def check_duplicate_matches(all_convs: List[Dict], excel_path: str, similarity_threshold: float = 0.95) -> None:
    """
    检查表中所有"问题"在json文件中是否有多个相似度≥95%的匹配
    若有多条匹配，输出问题所在行数和内容前50字
    """
    try:
        df = pd.read_excel(excel_path, sheet_name=0)
        print(f"\n开始检查重复匹配（阈值: {similarity_threshold:.0%}）...")
    except Exception as e:
        print(f"错误: 读取Excel文件 {excel_path} 失败：{str(e)}")
        return

    if "问题" not in df.columns:
        print("错误: Excel文件中缺少'问题'列，无法进行重复匹配检查")
        return

    # 记录有重复匹配的问题
    duplicate_issues = []

    for index, row in df.iterrows():
        row_number = index + 1  # 行号从1开始
        question = str(row["问题"]).strip()

        if not question:
            continue

        # 查找所有相似度达标的匹配
        matches = []
        for conv in all_convs:
            if "content" in conv:
                conv_content = str(conv["content"]).strip()
                similarity = calculate_similarity(conv_content, question)

                if similarity >= similarity_threshold:
                    matches.append({
                        "similarity": similarity,
                        "content": conv_content,
                        "id": conv.get("id", "未知ID")
                    })

        # 如果匹配数超过1，则记录为重复匹配
        if len(matches) > 1:
            # 按相似度排序
            matches.sort(key=lambda x: x["similarity"], reverse=True)
            duplicate_issues.append({
                "row_number": row_number,
                "question": question,
                "match_count": len(matches),
                "matches": matches
            })

    # 输出检查结果
    if duplicate_issues:
        print(f"\n发现 {len(duplicate_issues)} 个问题存在多个匹配：")
        for issue in duplicate_issues:
            print(f"\n行号: {issue['row_number']}")
            print(f"问题内容前50字: {issue['question'][:50]}...")
            print(f"匹配数量: {issue['match_count']}")
            print(" top 3 匹配（按相似度）:")
            for i, match in enumerate(issue['matches'][:3]):  # 只显示前3个匹配
                print(
                    f"  {i + 1}. 相似度: {match['similarity']:.2%}, ID: {match['id']}, 内容前50字: {match['content'][:50]}...")
    else:
        print(f"\n未发现存在多个匹配（≥{similarity_threshold:.0%}）的问题")



def load_json_files(json_paths: List[str]) -> List[Dict]:
    """
    加载多个JSON文件，提取每个文件中chat_record列表的对话数据，按id升序排列
    关键修改：针对每个JSON文件，先获取chat_record键对应的对话列表，再合并所有数据
    """
    all_conversations = []

    for path in json_paths:
        if not os.path.exists(path):
            print(f"警告: JSON文件 {path} 不存在，已跳过")
            continue

        try:
            with open(path, 'r', encoding='utf-8') as f:
                json_data = json.load(f)

                # 提取chat_record列表（核心修改点）
                if "chat_record" not in json_data:
                    print(f"警告: JSON文件 {path} 缺少'chat_record'键，已跳过")
                    continue

                chat_records = json_data["chat_record"]
                if not isinstance(chat_records, list):
                    print(f"警告: JSON文件 {path} 中'chat_record'的值不是列表，已跳过")
                    continue

                # 将当前文件的chat_record列表加入总对话列表
                all_conversations.extend(chat_records)

        except json.JSONDecodeError:
            print(f"警告: JSON文件 {path} 解析错误（格式非法），已跳过")
        except Exception as e:
            print(f"处理文件 {path} 时出错: {str(e)}，已跳过")

    # 按对话的id字段升序排列（确保对话顺序正确）
    # 若部分对话无id，默认按0排序（可根据实际情况调整）
    all_conversations_sorted = sorted(
        all_conversations,
        key=lambda x: x.get('id', 0)
    )
    return all_conversations_sorted


def find_conversation_range(
        all_convs: List[Dict],
        start_content: str,
        end_content: str,
        similarity_threshold: float = 0.95  # 95%相似度阈值
) -> Optional[List[Dict]]:
    """
    按内容定位对话的开始和结束位置，使用相似度匹配
    当存在多个开始匹配时，选择id最大的那个
    """
    start_candidates = []  # 存储所有符合条件的开始匹配
    end_index = None
    start_content_clean = str(start_content).strip()
    end_content_clean = str(end_content).strip()

    # 1. 定位开始位置：找出所有相似度达到阈值的匹配
    for i, conv in enumerate(all_convs):
        if "content" in conv:
            conv_content = str(conv["content"]).strip()
            similarity = calculate_similarity(conv_content, start_content_clean)

            if similarity >= similarity_threshold:
                start_candidates.append({
                    "index": i,
                    "similarity": similarity,
                    "id": conv.get('id', 0),  # 获取id用于比较
                    "content": conv_content
                })

    # 处理开始位置候选
    if not start_candidates:
        print(f"未找到足够相似的开始内容（阈值: {similarity_threshold:.0%}）: {start_content_clean[:50]}...")
        return None

    # 当存在多个候选时，选择id最大的那个
    if len(start_candidates) > 1:
        # 按id降序排序，取第一个（id最大）
        start_candidates.sort(key=lambda x: x["id"], reverse=True)
        best_start = start_candidates[0]
        print(
            f"发现 {len(start_candidates)} 个开始匹配，选择id最大的（ID: {best_start['id']}, 相似度: {best_start['similarity']:.2%}）")
        start_index = best_start["index"]
    else:
        # 只有一个匹配，直接使用
        start_index = start_candidates[0]["index"]
        print(f"找到开始匹配，相似度: {start_candidates[0]['similarity']:.2%}, ID: {start_candidates[0]['id']}")

    # 2. 定位结束位置：从开始位置往后，匹配专家模型的最终回答
    best_similarity = 0
    for i in range(start_index, len(all_convs)):
        if "content" in all_convs[i]:
            conv_content = str(all_convs[i]["content"]).strip()
            similarity = calculate_similarity(conv_content, end_content_clean)

            # 记录最高相似度的位置
            if similarity > best_similarity:
                best_similarity = similarity
                end_index = i

            # 如果达到阈值，直接使用该位置
            if similarity >= similarity_threshold:
                end_index = i
                print(f"找到结束匹配，相似度: {similarity:.2%}, ID: {all_convs[i].get('id', '未知')}")
                break

    # 如果没有找到达到阈值的，但有相似内容，使用最相似的
    if best_similarity < similarity_threshold and best_similarity > 0:
        print(f"未找到达到阈值的结束内容，使用最相似的（相似度: {best_similarity:.2%}）")

    if end_index is None:
        print(f"未找到任何相似的结束内容: {end_content_clean[:50]}...")
        return None

    # 返回完整对话片段（包含开始和结束的对话）
    return all_convs[start_index:end_index + 1]


def format_conversation(conversations: List[Dict]) -> str:
    """
    将对话列表格式化为要求的字符串格式，示例：
    {
    "用户：如何提升小学生课堂注意力？",
    "模型：可以通过减少环境干扰实现。"
    }
    关键：通过对话中的speaker字段区分“用户”和“模型”
    """
    formatted_lines = ["{"]  # 开头大括号

    for i, conv in enumerate(conversations):
        # 必要字段检查：确保有speaker（发言者）和content（内容）
        if "role" not in conv or "content" not in conv:
            print(f"警告: 对话id={conv.get('id', '未知')} 缺少'role'或'content'字段，已跳过")
            continue

        # 统一发言者名称（支持常见的英文/中文标识）
        speaker_raw = str(conv["role"]).lower()
        if speaker_raw == "user":
            speaker = "用户"
        elif speaker_raw == "assistant":
            speaker = "模型"
        else:
            print(f"警告: 未知发言者类型 '{conv['role']}'（对话id={conv.get('id', '未知')}），已跳过")
            continue

        # 处理内容（去除首尾空格，避免格式混乱）
        content = str(conv["content"]).strip()

        # 拼接当前对话行（最后一行不加逗号）
        line = f'  "{speaker}：{content}"'
        if i < len(conversations) - 1:
            line += ","  # 非最后一行加逗号分隔
        formatted_lines.append(line)

    formatted_lines.append("}")  # 结尾大括号
    return "\n".join(formatted_lines)  # 组合所有行并返回


def process_excel_file(
        excel_path: str,
        json_paths: List[str],
        output_path: Optional[str] = None,
        check_duplicates: bool = True,
        similarity_threshold: float = 0.95
) -> None:
    """
    主函数：读取Excel → 加载JSON对话 → 生成历史对话记录 → 保存新Excel
    """
    # 1. 读取Excel文件
    try:
        # 若Excel有多个sheet，可指定sheet_name（默认第一个）
        df = pd.read_excel(excel_path, sheet_name=0)
        print(f"成功读取Excel文件，共 {len(df)} 行数据")
    except Exception as e:
        print(f"错误: 读取Excel文件 {excel_path} 失败：{str(e)}")
        return

    # 2. 检查Excel是否有必要的列
    required_cols = ["问题", "专家模型给出的包含理论的回答"]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        print(f"错误: Excel文件缺少必要列：{', '.join(missing_cols)}")
        return

    # 3. 加载所有JSON中的对话数据（核心：提取chat_record列表）
    all_conversations = load_json_files(json_paths)
    if not all_conversations:
        print("错误: 未从任何JSON文件中加载到有效对话数据，程序终止")
        return
    print(f"成功加载 {len(all_conversations)} 条对话记录")

    #  检查重复匹配（如果需要）
    if check_duplicates:
        check_duplicate_matches(all_conversations, excel_path, similarity_threshold)

    # 4. 为Excel每行生成“历史对话记录”
    df["历史对话记录"] = ""  # 新增列
    for index, row in df.iterrows():
        print(f"\n正在处理第 {index + 1} 行（共 {len(df)} 行）")

        # 获取当前行的开始和结束内容（去除空格，避免匹配失败）
        start_content = str(row["问题"]).strip()
        end_content = str(row["专家模型给出的包含理论的回答"]).strip()

        # 跳过空内容（避免无效匹配）
        if not start_content or not end_content:
            print(f"第 {index + 1} 行：'问题'或'专家模型回答'为空，跳过")
            df.at[index, "历史对话记录"] = "{}"  # 空对话占位
            continue

        # 查找完整对话范围
        conv_range = find_conversation_range(all_conversations, start_content, end_content)
        if conv_range:
            # 格式化对话并写入Excel
            formatted_conv = format_conversation(conv_range)
            df.at[index, "历史对话记录"] = formatted_conv
            print(f"第 {index + 1} 行：成功生成对话记录（共 {len(conv_range)} 轮）")
        else:
            df.at[index, "历史对话记录"] = "{}"  # 未找到对话时的占位
            print(f"第 {index + 1} 行：未找到完整对话，已留空")

    # 5. 保存结果到新Excel
    if not output_path:
        # 默认输出路径：原Excel文件名后加“_with_history”（避免覆盖原文件）
        base_dir, file_name = os.path.split(excel_path)
        file_name_no_ext, ext = os.path.splitext(file_name)
        output_path = os.path.join(base_dir, f"{file_name_no_ext}_with_history{ext}")

    try:
        # 保存时不保留pandas的索引列
        df.to_excel(output_path, index=False, engine="openpyxl")
        print(f"\n处理完成！结果已保存至：{output_path}")
    except Exception as e:
        print(f"错误: 保存Excel文件 {output_path} 失败：{str(e)}")


if __name__ == "__main__":
    # --------------------------
        #这个文件是用来生成历史对话的，需要输入初始问题和专家模型的包含理论的回答，还有历史对话记录，程序会自动提取从初始问题到专家模型给出理论回答之间的历史对话记录。
    # --------------------------
    EXCEL_FILE_PATH = "类别与对应问题.xlsx"  # 例如："user_questions.xlsx"
    JSON_FILE_PATHS = [
        "chat_record_202509121204.json",  # 例如："chat_history_1.json"
        "chat_record_202509121205.json",  # 例如："chat_history_2.json"
        "chat_record_202509121205-1757649934892.json"  # 例如："chat_history_3.json"
    ]
    OUTPUT_FILE_PATH = None  # 默认为原Excel路径+_with_history，可手动指定（如："result.xlsx"）

    CHECK_DUPLICATES = True
    # 执行主流程
    process_excel_file(EXCEL_FILE_PATH, JSON_FILE_PATHS, OUTPUT_FILE_PATH, CHECK_DUPLICATES)