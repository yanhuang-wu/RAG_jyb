import pandas as pd
import os
# 导入同级fine_relevant_theory.py中的theory_search函数
from find_relevant_theory import theory_search
from typing import List, Dict, Optional
import asyncio

async def add_top5_theory_column(
        excel_path: str,
        output_path: Optional[str] = None,
        theory_col: str = "专家模型给出的包含理论的回答",  # 目标数据列名
        new_col: str = "返回的top_5理论"  # 新增列名
) -> None:
    """
    给Excel表格新增“返回的top_5理论”列，调用theory_search函数填充结果

    参数:
        excel_path: 原始Excel文件路径
        output_path: 结果Excel保存路径（默认在原路径后加"_with_top5"）
        theory_col: 存储“专家模型回答”的列名（默认符合需求）
        new_col: 新增列的名称（默认符合需求）
    """
    # 1. 读取Excel文件
    try:
        df = pd.read_excel(excel_path, sheet_name=0)
        print(f"成功读取Excel文件，共 {len(df)} 行数据")
    except Exception as e:
        print(f"❌ 读取Excel失败：{str(e)}")
        return

    # 2. 检查目标列是否存在
    if theory_col not in df.columns:
        print(f"❌ Excel中缺少必要列：{theory_col}")
        return

    # 3. 调用theory_search函数，为每行生成top5理论
    # 初始化新增列（避免部分行处理失败导致空值混乱）
    df[new_col] = ""
    for idx, row in df.iterrows():
        row_num = idx + 1  # 行号从1开始（更符合用户认知）
        model_answer = str(row[theory_col]).strip()  # 获取专家模型回答

        print(f"\n正在处理第 {row_num} 行...")
        # 跳过空的模型回答（避免无效调用）
        if not model_answer or model_answer.lower() in ["nan", "none"]:
            print(f"⚠️  第 {row_num} 行：专家模型回答为空，跳过")
            df.at[idx, new_col] = "[]"  # 用空列表字符串占位
            continue

        # 调用theory_search函数（捕获函数可能抛出的异常）
        try:
            top5_theories = await theory_search(model_answer)
            # 验证返回格式是否为list[dict]（避免函数返回格式异常）
            if not isinstance(top5_theories, list) or (top5_theories and not isinstance(top5_theories[0], dict)):
                print(f"⚠️  第 {row_num} 行：theory_search返回格式错误（需list[dict]），跳过")
                df.at[idx, new_col] = "[]"
                continue
            # 将list[dict]转为字符串存入Excel（便于查看和后续处理）
            df.at[idx, new_col] = str(top5_theories)
            print(f"✅ 第 {row_num} 行：成功生成{len(top5_theories)}条理论")
        except Exception as e:
            print(f"⚠️  第 {row_num} 行：调用theory_search失败：{str(e)}，跳过")
            df.at[idx, new_col] = "[]"

    # 4. 保存结果Excel
    if not output_path:
        # 默认保存路径：原文件路径后加"_with_top5"（避免覆盖原文件）
        base_dir, filename = os.path.split(excel_path)
        name_no_ext, ext = os.path.splitext(filename)
        output_path = os.path.join(base_dir, f"{name_no_ext}_with_top5{ext}")

    # 新增：打印保存前的所有列名，确认无丢失
    print("=" * 50)
    print("即将保存的所有列名：")
    for i, col in enumerate(df.columns, 1):
        print(f"{i}. {col}")
    print("=" * 50)

    try:
        df.to_excel(output_path, index=False, engine="openpyxl")
        print(f"\n🎉 处理完成！结果已保存至：{output_path}")
    except Exception as e:
        print(f"❌ 保存Excel失败：{str(e)}")
        return


# ------------------- 执行入口 -------------------
if __name__ == "__main__":
    # 请根据你的实际文件路径修改
    INPUT_EXCEL_PATH = "../history_record/类别与对应问题_with_history.xlsx"  # 例如："model_answers.xlsx"
    OUTPUT_EXCEL_PATH = None  # 默认为原路径+_with_top5，可手动指定（如："result.xlsx"）


    # 1. 定义异步主函数
    async def main():
        # 2. 用 await 调用异步函数
        await add_top5_theory_column(
            excel_path=INPUT_EXCEL_PATH,
            output_path=OUTPUT_EXCEL_PATH
        )


    # 3. 启动事件循环，执行异步主函数
    asyncio.run(main())