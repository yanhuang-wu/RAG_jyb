import os
import argparse
from pynvml import *
import asyncio

import torch
import uvicorn
from elasticsearch import AsyncElasticsearch
from fastapi import FastAPI
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer
import logging
import asyncio
from pydantic import BaseModel, Field


# 创建输入形式
class TextItem(BaseModel):
    text: str
    index: str = Field(default="theory_stella")

# 确保CUDA可用
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# 加载embedding模型和reranking模型到全局变量
embedding_model = None
reranking_model = None


def load_models():
    global embedding_model, reranking_model
    # 加载embedding模型
    stella_path = "hdd/Data-d/Model_scope/reranker-models/models--infgrad--stella-large-zh-v3-1792d/snapshots/d5d39eb8cd11c80a63df53314e59997074469f09"
    user = os.environ.get("USER")
    embedding_model_path = os.path.join("/home", user, stella_path)
    embedding_model = SentenceTransformer(embedding_model_path)
    embedding_model.to(device)

    # 加载reranking模型
    zpoint_path = "hdd/Data-d/Model_scope/reranker-models/models--iampanda--zpoint_large_embedding_zh/snapshots/8f14816e0f15ed68c01a1636b63f954c92cae503"
    reranking_model_path = os.path.join("/home", user, zpoint_path)
    reranking_model = SentenceTransformer(reranking_model_path)
    reranking_model.to(device)


# 在应用启动时加载模型
load_models()

# 初始化Elastic Search客户端
es_client = AsyncElasticsearch(
    "http://192.168.0.106:9200",
    verify_certs=False,
    connections_per_node=400,
    request_timeout=30 * 60,
)


async def find_theory(index, inputs, top_k):
    input_vectors = embedding_model.encode(inputs, batch_size=64).tolist()
    body = {
        "size": top_k,  # 返回的结果数量
        "query": {
            "script_score": {    # 基于自定义脚本计算分数的查询
                "query": {"match_all": {}},# 基础查询：匹配所有文档（后续通过脚本过滤）
                "script": {
                    "params": {"query_vector": input_vectors, "num_candidates": top_k},
                    # 计算输入向量与文档向量的余弦相似度，并加1（确保结果为正数）
                    "source": "cosineSimilarity(params.query_vector,  'embed_vector') + 1.0",
                },
            }
        },
        "_source": [  # 只返回指定字段，减少数据传输
            "meta_data.theorist",  # 理论家
            "meta_data.theory_name", # 理论名称
            "theory_content",  # 理论内容
        ],  # 只返回需要的字段
    }
    
    max_retries = 3
    retry_count = 0
    while retry_count < max_retries:
        try:
            # 调用 Elasticsearch 异步客户端执行查询
            response = await es_client.search(index=index, body=body)
            hits = response["hits"]["hits"]
            if hits:
                break
            else:
                raise NoHitsError("Query executed successfully, but no hits found.")
        except Exception as e:
            retry_count += 1
            if retry_count >= max_retries:
                raise e
    return hits


async def find_relevant_sentence(index, query):
    """
        查找用户的输入中，最像理论的那一句话
        用。拆分成一个个句子，用Elasticsearch去理论库中向量查询，返回得分最高的那个句子
    """
    sentences = query.split(" 。")
    sentences = [sentence + "。" for sentence in sentences if sentence.strip()]

    if not sentences:
        raise ValueError("No valid sentences found in the input query.")

    # 使用并发处理句子
    tasks = [find_theory(index, sentence, top_k=1) for sentence in sentences] #创建一个包含多个 “异步任务对象” 的列表
    scores = await asyncio.gather(*tasks)  #解包tasks，对每个异步任务开始执行
    
    highest_score = -1
    idx_highest_score = -1
    for idx, hits in enumerate(scores):
        if hits:
            score = hits[0]["_score"]
            if score > highest_score:
                highest_score = score
                idx_highest_score = idx

    if idx_highest_score == -1:
        raise ValueError("No valid scores found.")

    return sentences[idx_highest_score]


async def find_relevant_theory(index, input):
    theorists = []
    theory_names = []
    theory_contents = []
    try:
        # 初筛10个相关理论
        hits = await find_theory(index, input, top_k=10)
    except Exception as e:
        logging.error(
            f"Request  ID: {request.state.request_id},  Error in find relevant theory: {e}"
        )
        raise e

    theorists.extend([hit["_source"]["meta_data"]["theorist"] for hit in hits])
    theory_names.extend([hit["_source"]["meta_data"]["theory_name"] for hit in hits])
    theory_contents.extend([hit["_source"]["theory_content"] for hit in hits])

    #reranking_model 是专门用于精细排序的 SentenceTransformer 模型，比初步检索的embedding_model更关注文本的语义细节。
    input_vector = reranking_model.encode([input], normalize_embeddings=False)
    candidate_vector = reranking_model.encode(
        theory_contents, normalize_embeddings=False
    )

    # 使用reranker重新把10个相关理论排序
    n_dims = 640
    input_vector = input_vector[:, :n_dims]  # 选择第0维的所有，加第一维的640
    candidate_vector = candidate_vector[:, :n_dims]
    similarities = input_vector @ candidate_vector.T  # 矩阵乘法，.T为转置，等价于余弦相似度的简化计算

    # 获取相似度最高的前5个理论索引（从高到低排序）
    # argsort默认返回从小到大的索引，通过[::-1]反转得到从大到小
    top5_indices = similarities.argsort()[0][-5:][::-1]

    # 收集前5个理论的信息
    top5_theories = []
    for idx in top5_indices:
        top5_theories.append({
            "theorist": theorists[idx],
            "theory_name": theory_names[idx],
            "theory_content": theory_contents[idx],
            "similarity": float(similarities[0][idx])  # 新增相似度值
        })

    return top5_theories

async def theory_search(text):
    # 阶段1：查找用户的提问中最像理论的句子
    item = TextItem(text=text)
    query = item.text
    index = item.index
    sentence = await find_relevant_sentence(index, query)
    # 阶段2：查找相关理论
    relevant_theory = await find_relevant_theory(index, sentence)
    return relevant_theory


if __name__ == "__main__":
    # 确保在关键GPU操作后同步
    torch.cuda.synchronize()
    item = TextItem()
    theory_search(item)


