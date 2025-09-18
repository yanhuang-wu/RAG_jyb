import pandas as pd
import json
import re


def process_dialogue_str(non_std_json_str):
    """
    第一步处理：仅替换外层{}为[]，返回字符串格式（不转列表，为后续新列处理留基础）
    """
    if pd.isna(non_std_json_str) or non_std_json_str.strip() == "":
        return ""  # 空值返回空字符串，避免后续处理报错

    # 替换外层大括号为中括号（只处理首尾的{}）
    cleaned_str = non_std_json_str.strip()
    if cleaned_str.startswith("{"):
        cleaned_str = "[" + cleaned_str[1:]
    if cleaned_str.endswith("}"):
        cleaned_str = cleaned_str[:-1] + "]"

    return cleaned_str  # 返回处理后的字符串（如 ["用户：xxx","模型：xxx", ...]）


def remove_content_after_last_comma(dialogue_str):
    """
    核心逻辑：找到字符串中最后一个英文逗号“,”，去除逗号后除“]”外的所有内容
    示例：["用户：a","模型：b", 多余内容] → ["用户：a","模型：b"]
    """
    if not dialogue_str or dialogue_str.strip() == "":
        return ""  # 空字符串直接返回

    # 1. 找到最后一个英文逗号的位置（关键：用rfind从右向左找第一个“,”）
    last_comma_idx = dialogue_str.rfind(",")
    if last_comma_idx == -1:
        # 没有找到逗号，直接返回原字符串（确保结构完整）
        return dialogue_str.strip()

    # 2. 提取“逗号前的内容” + “逗号后到]为止的内容”（只保留]，删除中间多余内容）
    # 先取逗号前的部分
    content_before_comma = dialogue_str[:last_comma_idx]
    final_str = content_before_comma + "]"

    return final_str


def process_dialogue_excel(input_excel_path, output_excel_path):
    """主函数：完成原列处理→新列生成→保存Excel"""
    # 1. 读取Excel
    try:
        df = pd.read_excel(input_excel_path, engine="openpyxl")
    except FileNotFoundError:
        raise FileNotFoundError(f"输入文件不存在：{input_excel_path}")
    except Exception as e:
        raise Exception(f"读取Excel失败：{str(e)}")

    # 检查目标列
    if "历史对话记录" not in df.columns:
        raise ValueError("未找到'历史对话记录'列，请检查列名")

    # 2. 处理原列：替换外层{}为[]（返回字符串）
    df["历史对话记录"] = df["历史对话记录"].apply(process_dialogue_str)

    # 3. 创建新列：调用清理函数，去除最后一个逗号后除]外的内容
    df["历史对话记录(不含专家模型包含理论的回答)"] = df["历史对话记录"].apply(remove_content_after_last_comma)

    # 4. 保存新Excel
    try:
        df.to_excel(output_excel_path, index=False, engine="openpyxl")
        print(f"处理完成！新文件已保存至：{output_excel_path}")
    except Exception as e:
        raise Exception(f"保存Excel失败：{str(e)}")


# --------------------------
# 请根据你的实际文件路径修改以下参数
# --------------------------
INPUT_EXCEL_PATH = "类别与对应问题_with_history_with_top5.xlsx"  # 例如："../data/原始对话数据.xlsx"
OUTPUT_EXCEL_PATH = "类别与对应问题_with_history_with_top5_version1.xlsx"  # 例如："../data/处理后对话数据.xlsx"

# 执行处理
if __name__ == "__main__":
    process_dialogue_excel(INPUT_EXCEL_PATH, OUTPUT_EXCEL_PATH)