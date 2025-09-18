import asyncio
import csv
import aiohttp  # 需要导入aiohttp用于异步HTTP请求
from elasticsearch import AsyncElasticsearch
from typing import List, Dict, Tuple

# 初始化ES客户端
es_client = AsyncElasticsearch(
    "http://192.168.0.106:9200",
    verify_certs=False,
    connections_per_node=400,
    request_timeout=30 * 60,
)


async def fetch_all_theories() -> List[Dict]:
    """从ES获取所有理论数据"""
    theories = []
    scroll = "5m"  # 滚动超时时间
    # 初始搜索请求
    response = await es_client.search(
        index="theory_stella",
        query={"match_all": {}},
        size=100,  # 每次获取100条
        scroll=scroll
    )
    scroll_id = response["_scroll_id"]
    hits = response["hits"]["hits"]
    theories.extend(hits)

    # 滚动获取剩余数据
    while len(hits) > 0:
        response = await es_client.scroll(
            scroll_id=scroll_id,
            scroll=scroll
        )
        scroll_id = response["_scroll_id"]
        hits = response["hits"]["hits"]
        theories.extend(hits)

    return theories


async def validate_theory(theorist: str, theory_name: str, theory_content: str) -> Tuple[int, float]:
    """
    通过Qwen2.5大模型验证理论
    返回值：(理论家是否提出该理论, 理论与内容的匹配度)
    """
    # 构建提示词内容
    prompt_content = f"""###背景###
你是一位经验丰富的心理教育专家，熟悉国内外各种心理学理论。
请完成两个判断：
1. 判断理论家<{theorist}>是否提出过名为<{theory_name}>的理论？若没有输出0，有输出1。
2. 判断上述理论是否对应以下理论内容？若完全不对应输出0，完全对应输出1，若部分对应则输出0.5。理论内容：<{theory_content}>
请仅返回两个数字，用逗号分割，不要有其他内容"""

    # 构建请求参数
    request_data = {
        "model": "model",
        "stop": ["<|endoftext|>", "<|im_end|>"],
        "messages": [
            {
                "role": "user",
                "content": prompt_content
            }
        ],
        "temperature": 0,
        "top_p": 0.9,
        "top_k": 20,
        "repetition_penalty": 1.05
    }

    # 发送异步POST请求到Qwen2.5接口
    async with aiohttp.ClientSession() as session:
        try:
            async with session.post(
                    "http://192.168.0.133:7020/v1/chat/completions",
                    json=request_data,
                    timeout=60  # 设置超时时间为60秒
            ) as response:
                if response.status == 200:
                    result = await response.json()
                    # 解析大模型返回的结果
                    # 假设返回格式符合OpenAI规范，内容在choices[0].message.content中
                    model_output = result["choices"][0]["message"]["content"].strip()
                    # 分割结果为两个数值
                    parts = model_output.split(',')
                    if len(parts) == 2:
                        has_theory = int(parts[0].strip())
                        content_match = float(parts[1].strip())
                        return (has_theory, content_match)
                    else:
                        # 格式错误时返回默认值
                        print(f"格式错误：大模型返回内容格式不符合要求，原始输出为：{model_output}")
                        return (0, 0.0)
                else:
                    # 接口返回非200状态码时返回默认值
                    print(f"接口请求失败，状态码：{response.status}")
                    return (0, 0.0)
        except Exception as e:
            # 捕获异常并返回默认值
            print(f"调用大模型时发生错误：{str(e)}")
            return (0, 0.0)


async def process_theories() -> None:
    """处理所有理论并导出到CSV"""
    theories = await fetch_all_theories()
    results = []

    # 处理每个理论
    for theory in theories:
        theory_id = theory["_id"]
        source = theory["_source"]
        meta_data = source["meta_data"]

        theorist = meta_data.get("theorist", "")
        theory_name = meta_data.get("theory_name", "")
        theory_content = source.get("theory_content", "")

        # 验证理论
        has_theory, content_match = await validate_theory(theorist, theory_name, theory_content)

        # 保存结果
        results.append({
            "id": theory_id,
            "theorist": theorist,
            "theory_name": theory_name,
            "has_theory": has_theory,
            "content_match": content_match
        })
        print(f"处理完成: {theory_id} - {theorist} - {theory_name}")

    # 导出到CSV
    with open("theory_validation_results.csv", "w", newline="", encoding="utf-8") as f:
        fieldnames = ["id", "theorist", "theory_name", "has_theory", "content_match"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)

        writer.writeheader()
        for result in results:
            writer.writerow(result)

    print(f"处理完成，共{len(results)}条记录，已导出到theory_validation_results.csv")


if __name__ == "__main__":
    asyncio.run(process_theories())
