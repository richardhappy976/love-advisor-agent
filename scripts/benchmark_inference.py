"""推理加速基准测试（实测，非估算）

测量项：
1. 冷启动：模型加载、Faiss 建索引、首次推理耗时（即后台预热为首个请求省下的时间）
2. 检索质量：BM25 / 稠密 / RRF / RRF+Rerank / RRF+条件Rerank 的 Hit@5、MRR@10
   - 标题代理集：小节标题作查询，该小节的 chunk 为相关（标题文字出现在 chunk 中，绝对值偏高且偏向 BM25）
   - LLM 反向生成集（检测到 Bonsai 时）：LLM 把 chunk 改写成不含原文术语的口语困扰，原 chunk 为相关
3. 检索延迟：优化前调用方式 vs 优化后（同一 CrossEncoder 模型，只比较调用方式）
4. 多级缓存：RAG 未命中 / L1 / L2(Redis) / L3(磁盘) 耗时
5. LLM（检测到新版 Bonsai 时）：KV Cache 前缀复用前后的 prefill 耗时；非流式总耗时 vs 流式首字延迟
6. 端到端（检测到 Bonsai 时）：串行 vs 分析∥检索并行；流式接口首个事件 / 首 token 时间
7. OCR（安装 paddleocr 时）：方向分类器开/关耗时与文字一致性、缓存命中耗时

运行：python scripts/benchmark_inference.py
结果：data/benchmark/results.json
可选环境变量：BENCH_SKIP_LLM=1 跳过 LLM 测试；BENCH_LLM_URL 指定 Bonsai 地址；BENCH_GEN_QUERIES 生成查询数（默认 60）
"""

import asyncio
import difflib
import json
import logging
import os
import pickle
import platform
import random
import resource
import statistics
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)  # Agent 内部使用相对路径（data/vectorstore 等）

import httpx
import numpy as np

OUT_DIR = ROOT / "data" / "benchmark"
RESULTS = {}


# ============================================================================
# 工具函数
# ============================================================================

def ms(t0: float) -> float:
    return (time.perf_counter() - t0) * 1000


def summarize(values):
    """耗时统计（毫秒）"""
    values = sorted(values)
    return {
        "mean_ms": round(statistics.mean(values), 2),
        "p50_ms": round(values[len(values) // 2], 2),
        "p95_ms": round(values[min(len(values) - 1, int(len(values) * 0.95))], 2),
        "n": len(values),
    }


def repeat_ms(fn, n: int):
    out = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        out.append(ms(t0))
    return out


def drop_pct(before: float, after: float) -> float:
    """耗时下降百分比"""
    return round((before - after) / before * 100, 1) if before else 0.0


def peak_rss_gb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS 单位为字节，Linux 为 KB
    return round(rss / (1024 ** 3) if sys.platform == "darwin" else rss / (1024 ** 2), 2)


# ============================================================================
# 1. 冷启动
# ============================================================================

def load_retriever():
    from src.retrieval.hybrid_retriever import HybridRetriever

    res = {}
    t0 = time.perf_counter()
    retriever = HybridRetriever(vectorstore_path=ROOT / "data" / "vectorstore", use_reranker=True)
    res["model_load_ms"] = round(ms(t0), 1)

    t0 = time.perf_counter()
    with open(ROOT / "data" / "vectorstore" / "bm25_index.pkl", "rb") as f:
        data = pickle.load(f)
    retriever.bm25_index = data["bm25_index"]
    retriever.chunks = data["chunks"]
    res["bm25_load_ms"] = round(ms(t0), 1)

    t0 = time.perf_counter()
    res["faiss_loaded"] = retriever.load_dense_index()
    res["faiss_build_ms"] = round(ms(t0), 1)

    smart = retriever.smart_rerank
    retriever.smart_rerank = False
    t0 = time.perf_counter()
    retriever.retrieve_batch(["女生回复很慢怎么办"], top_k=5)
    res["first_query_ms"] = round(ms(t0), 1)
    warm = repeat_ms(lambda: retriever.retrieve_batch(["女生回复很慢怎么办"], top_k=5), 5)
    retriever.smart_rerank = smart
    res["warm_query_ms"] = round(statistics.mean(warm), 1)

    res["cold_total_ms"] = round(
        res["model_load_ms"] + res["bm25_load_ms"] + res["faiss_build_ms"] + res["first_query_ms"], 1
    )
    res["first_request_saved_ms"] = round(res["cold_total_ms"] - res["warm_query_ms"], 1)
    res["num_chunks"] = len(retriever.chunks)
    res["embedding_dim"] = int(retriever.faiss_index.d) if retriever.faiss_index is not None else None
    res["device"] = str(retriever.embedding_model.device)
    return retriever, res


# ============================================================================
# LLM 工具
# ============================================================================

def detect_llm():
    if os.getenv("BENCH_SKIP_LLM"):
        return None
    candidates = [os.getenv("BENCH_LLM_URL")] if os.getenv("BENCH_LLM_URL") else [
        "http://127.0.0.1:8080", "http://127.0.0.1:8000"
    ]
    for url in candidates:
        try:
            r = httpx.get(f"{url}/v1/models", timeout=3)
            if r.status_code == 200 and "Bonsai" in r.text:
                return url
        except Exception:
            pass
    return None


def chat(url, messages, max_tokens, temperature=0.3, timeout=600):
    r = httpx.post(f"{url}/v1/chat/completions", json={
        "messages": messages, "max_tokens": max_tokens, "temperature": temperature,
    }, timeout=timeout)
    r.raise_for_status()
    body = r.json()
    return body["choices"][0]["message"]["content"], body.get("usage", {})


def chat_stream(url, messages, max_tokens, temperature=0.3, timeout=600):
    """返回 (客户端首字延迟 ms, 客户端总耗时 ms, 文本, usage)"""
    t0 = time.perf_counter()
    first, text, usage = None, [], {}
    with httpx.stream("POST", f"{url}/v1/chat/completions", json={
        "messages": messages, "max_tokens": max_tokens, "temperature": temperature, "stream": True,
    }, timeout=timeout) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            data = json.loads(line[6:])
            if "usage" in data:
                usage = data["usage"]
            piece = data.get("choices", [{}])[0].get("delta", {}).get("content")
            if piece:
                if first is None:
                    first = ms(t0)
                text.append(piece)
    return first, ms(t0), "".join(text), usage


def evict_kv(url):
    """用与业务 prompt 无公共前缀的短请求挤掉服务端 KV Cache 槽位，制造冷 prefill"""
    for i in range(int(os.getenv("PROMPT_CACHE_SLOTS", "2")) + 1):
        chat(url, [{"role": "user", "content": f"随便说一个数字{i}{time.time()}"}], max_tokens=1)


def analysis_messages(sample):
    from src.llm.prompts import ANALYSIS_SYSTEM_PROMPT, ANALYSIS_PROMPT
    conv = "\n".join(f"[{m['timestamp']}] {m['sender']}: {m['content']}" for m in sample["conversation"])
    return [
        {"role": "system", "content": ANALYSIS_SYSTEM_PROMPT},
        {"role": "user", "content": ANALYSIS_PROMPT.format(
            conversation_text=conv,
            user_description=sample["user_profile"]["description"],
            historical_context="无历史记忆",
        )},
    ]


# ============================================================================
# 2. 检索质量
# ============================================================================

def title_queries(chunks, limit=200):
    """小节标题 → 该小节全部 chunk"""
    groups = defaultdict(set)
    for i, c in enumerate(chunks):
        title = c.metadata.get("section_path", "").split(" > ")[-1].strip()
        if title and title != "root" and len(title) >= 4:
            groups[(c.metadata.get("document_id"), title)].add(i)
    items = [(title, rel) for (_, title), rel in groups.items()]
    random.Random(42).shuffle(items)
    return items[:limit]


def llm_queries(url, chunks, n):
    """LLM 把 chunk 反向改写成口语困扰（结果缓存到磁盘，重跑不重复生成）"""
    cache_file = OUT_DIR / "llm_queries.json"
    cached = json.loads(cache_file.read_text(encoding="utf-8")) if cache_file.exists() else {}
    idxs = list(range(len(chunks)))
    random.Random(7).shuffle(idxs)
    out = []
    for i in idxs[:n]:
        cid = chunks[i].chunk_id
        if cid not in cached:
            prompt = ("下面是一段恋爱技巧教材。请站在一个正在为感情困扰的普通用户角度，"
                      "写一句他会问的口语化问题，描述自己遇到的情况。"
                      "不要使用教材里的专业术语，不要解释，只输出这一句话。\n\n" + chunks[i].content[:600])
            try:
                text, _ = chat(url, [{"role": "user", "content": prompt}], max_tokens=200, temperature=0.7)
                text = text.split("</think>")[-1].strip().split("\n")[0].strip().strip('"“”')
            except Exception as e:
                print(f"  生成查询失败: {e}")
                continue
            if text:
                cached[cid] = text
                cache_file.write_text(json.dumps(cached, ensure_ascii=False, indent=1), encoding="utf-8")
        if cid in cached:
            out.append((cached[cid], {i}))
    return out


def eval_quality(retriever, queries, top_k=5, cand=20):
    """各检索配置的 Hit@5 / MRR@10（直接使用生产代码的召回、融合与精排函数）"""
    names = ["bm25", "dense", "rrf", "rrf_rerank", "rrf_smart_rerank"]
    ranks = {n: [] for n in names}
    skipped = agree = 0
    texts = [q for q, _ in queries]
    embs = np.vstack([retriever._encode_queries(texts[i:i + 32]) for i in range(0, len(texts), 32)])

    for (q, rel), emb in zip(queries, embs):
        bm25 = retriever._bm25_retrieve(q, top_k=cand)
        dense = retriever._dense_search(emb, top_k=cand)
        fused = retriever._rrf_fusion(bm25, dense, k=60)
        reranked = retriever._rerank_batch([(q, fused[:cand])], top_k=10)[0]
        ids = lambda rs: [retriever.chunk_id_to_idx[r["chunk_id"]] for r in rs]

        ranks["bm25"].append([i for i, _ in bm25])
        ranks["dense"].append([i for i, _ in dense])
        ranks["rrf"].append(ids(fused))
        ranks["rrf_rerank"].append(ids(reranked))
        if retriever.rrf_ranking_is_stable(bm25, dense, top_k):
            skipped += 1
            smart = ids(fused)
        else:
            smart = ids(reranked)
        agree += set(smart[:top_k]) == set(ids(reranked)[:top_k])
        ranks["rrf_smart_rerank"].append(smart)

    def hit(r, rel):
        return float(any(i in rel for i in r[:5]))

    def rr(r, rel):
        return next((1.0 / (p + 1) for p, i in enumerate(r[:10]) if i in rel), 0.0)

    rels = [rel for _, rel in queries]
    res = {
        n: {
            "hit@5": round(statistics.mean(hit(r, rel) for r, rel in zip(ranks[n], rels)), 3),
            "mrr@10": round(statistics.mean(rr(r, rel) for r, rel in zip(ranks[n], rels)), 3),
        }
        for n in names
    }
    res["n_queries"] = len(queries)
    res["smart_rerank_skip_rate"] = round(skipped / len(queries), 3)
    res["smart_vs_always_top5_agreement"] = round(agree / len(queries), 3)
    return res


# ============================================================================
# 3. 检索延迟（优化前 vs 优化后）
# ============================================================================

def realistic_variant_sets(samples):
    """与线上一致：用户描述 + 最近对方消息 → 查询改写 → 前 3 个变体"""
    from src.retrieval.query_rewriter import QueryRewriter
    rw = QueryRewriter()
    raw = [
        "女生回复很慢，消息也变短了，怎么办？",
        "约她出来玩被拒绝了",
        "聊天总是聊不下去",
        "冷战三天了要不要先低头",
        "暧昧很久了要不要表白",
    ]
    for s in samples:
        others = [m["content"] for m in s["conversation"] if m["sender"] == "对方"]
        raw.append(" ".join([s["user_profile"]["description"]] + others[-3:]))
    return [rw.rewrite(q)[:3] for q in raw]


def old_retrieve(retriever, variants, top_k=5):
    """优化前的调用方式：每个变体单独编码、Chroma 检索、对全部融合结果逐变体精排"""
    out = []
    for q in variants:
        emb = retriever.embedding_model.encode(q, normalize_embeddings=True)
        bm25 = retriever._bm25_retrieve(q, top_k=20)
        dense = retriever._chroma_search(emb, top_k=20)
        fused = retriever._rrf_fusion(bm25, dense, k=60)
        out.append(retriever._rerank_batch([(q, fused)], top_k=top_k)[0])
    return out


def bench_latency(retriever, variant_sets, rounds=5):
    res = {}

    def run_old():
        for vs in variant_sets:
            old_retrieve(retriever, vs)

    def run_new(smart):
        retriever.smart_rerank = smart
        for vs in variant_sets:
            retriever.retrieve_batch(vs, top_k=5)

    run_old(); run_new(False)  # 预热
    old = repeat_ms(run_old, rounds)
    always = repeat_ms(lambda: run_new(False), rounds)
    s0 = dict(retriever.stats)
    smart = repeat_ms(lambda: run_new(True), rounds)
    retriever.smart_rerank = True

    per = len(variant_sets)
    res["old_per_request"] = summarize([t / per for t in old])
    res["new_batch_per_request"] = summarize([t / per for t in always])
    res["new_batch_smart_per_request"] = summarize([t / per for t in smart])
    res["speedup_batch"] = round(res["old_per_request"]["mean_ms"] / res["new_batch_per_request"]["mean_ms"], 2)
    res["speedup_total"] = round(res["old_per_request"]["mean_ms"] / res["new_batch_smart_per_request"]["mean_ms"], 2)
    res["latency_drop_pct"] = drop_pct(res["old_per_request"]["mean_ms"], res["new_batch_smart_per_request"]["mean_ms"])
    executed = retriever.stats["rerank_executed"] - s0["rerank_executed"]
    skipped = retriever.stats["rerank_skipped"] - s0["rerank_skipped"]
    res["realistic_rerank_skip_rate"] = round(skipped / max(1, executed + skipped), 3)

    # 精排 pair 数：优化前对全部融合候选精排
    old_pairs = new_pairs = 0
    for vs in variant_sets:
        for q in vs:
            emb = retriever.embedding_model.encode(q, normalize_embeddings=True)
            fused = retriever._rrf_fusion(retriever._bm25_retrieve(q, 20), retriever._dense_search(emb, 20))
            old_pairs += len(fused)
            new_pairs += min(len(fused), retriever.rerank_candidates)
    res["rerank_pairs_per_request_old"] = round(old_pairs / per, 1)
    res["rerank_pairs_per_request_new"] = round(new_pairs / per, 1)

    # 编码：逐条 vs 批量
    vs = variant_sets[0]
    loop = repeat_ms(lambda: [retriever.embedding_model.encode(q, normalize_embeddings=True) for q in vs], 20)
    batch = repeat_ms(lambda: retriever._encode_queries(vs), 20)
    res["encode_loop"] = summarize(loop)
    res["encode_batch"] = summarize(batch)

    # 稠密检索：Chroma vs Faiss
    emb = retriever._encode_queries(["女生回复很慢怎么办"])[0]
    res["dense_chroma"] = summarize(repeat_ms(lambda: retriever._chroma_search(emb, 20), 50))
    if retriever.faiss_index is not None:
        res["dense_faiss"] = summarize(repeat_ms(lambda: retriever._faiss_search(emb, 20), 50))
        a = {i for i, _ in retriever._chroma_search(emb, 20)}
        b = {i for i, _ in retriever._faiss_search(emb, 20)}
        res["faiss_chroma_top20_overlap"] = round(len(a & b) / 20, 3)
    return res


# ============================================================================
# 4. 多级缓存
# ============================================================================

async def bench_cache():
    import src.agents.research_agent as ra_mod
    from src.agents.research_agent import ResearchAgent
    from src.utils.cache import MultiLevelCache
    from src.utils.opt_config import get_opt_config

    cfg = get_opt_config().get("cache", {})
    tmp = tempfile.mkdtemp(prefix="bench_cache_")
    agent = ResearchAgent()
    agent._initialize()
    res = {}
    original = ra_mod.get_cache
    try:
        def fresh(redis):
            c = MultiLevelCache(cache_dir=tmp, redis_url=cfg.get("redis_url") if redis else None,
                                key_prefix="love_advisor_bench")
            ra_mod.get_cache = lambda: c
            return c

        q = "女生回复很慢，消息也变短了，怎么办？"
        fresh(redis=False)
        t0 = time.perf_counter(); await agent._rag_search(q, 5); res["miss_ms"] = round(ms(t0), 2)
        t0 = time.perf_counter(); await agent._rag_search(q, 5); res["l1_hit_ms"] = round(ms(t0), 3)
        fresh(redis=False)  # 新实例：L1 为空，只能从磁盘命中
        t0 = time.perf_counter(); await agent._rag_search(q, 5); res["l3_disk_hit_ms"] = round(ms(t0), 3)

        c = fresh(redis=True)
        res["redis_available"] = c.redis is not None
        if c.redis is not None:
            q2 = q + "？"
            await agent._rag_search(q2, 5)       # 写入 Redis
            fresh(redis=True)
            for p in Path(tmp).glob("*.json"):   # 删掉磁盘层，确保只能从 Redis 命中
                p.unlink()
            t0 = time.perf_counter(); await agent._rag_search(q2, 5); res["l2_redis_hit_ms"] = round(ms(t0), 3)
        res["hit_speedup_vs_miss_l1"] = round(res["miss_ms"] / max(res["l1_hit_ms"], 1e-3), 1)
    finally:
        ra_mod.get_cache = original
    return res

# @@CONTINUE@@


# ============================================================================
# 主函数
# ============================================================================

async def main():
    print("=" * 70)
    print("Love Advisor 推理加速基准测试")
    print("=" * 70)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------------------
    # 1. 冷启动测试
    # -------------------------------------------------------------------------
    print("\n[1/4] 冷启动测试...")
    retriever, cold_res = load_retriever()
    RESULTS["cold_start"] = cold_res
    print(f"  模型加载: {cold_res['model_load_ms']}ms")
    print(f"  BM25 加载: {cold_res['bm25_load_ms']}ms")
    print(f"  Faiss 构建: {cold_res['faiss_build_ms']}ms")
    print(f"  首次查询: {cold_res['first_query_ms']}ms")
    print(f"  → 冷启动总计: {cold_res['cold_total_ms']}ms")
    print(f"  → 预热为首次请求节省: {cold_res['first_request_saved_ms']}ms")

    # -------------------------------------------------------------------------
    # 2. 检索质量测试
    # -------------------------------------------------------------------------
    print("\n[2/4] 检索质量测试...")

    # 标题查询集
    title_qs = title_queries(retriever.chunks, limit=100)
    print(f"  标题查询集: {len(title_qs)} 条")
    title_qual = eval_quality(retriever, title_qs, top_k=5, cand=20)
    RESULTS["quality_title"] = title_qual
    print(f"    BM25      | Hit@5={title_qual['bm25']['hit@5']:.3f} MRR={title_qual['bm25']['mrr@10']:.3f}")
    print(f"    Dense     | Hit@5={title_qual['dense']['hit@5']:.3f} MRR={title_qual['dense']['mrr@10']:.3f}")
    print(f"    RRF       | Hit@5={title_qual['rrf']['hit@5']:.3f} MRR={title_qual['rrf']['mrr@10']:.3f}")
    print(f"    +Rerank   | Hit@5={title_qual['rrf_rerank']['hit@5']:.3f} MRR={title_qual['rrf_rerank']['mrr@10']:.3f}")
    print(f"    +Smart    | Hit@5={title_qual['rrf_smart_rerank']['hit@5']:.3f} MRR={title_qual['rrf_smart_rerank']['mrr@10']:.3f}")
    print(f"    Smart 跳过率: {title_qual['smart_rerank_skip_rate']:.1%}")

    # LLM 生成查询集（如果有 Bonsai）
    llm_url = detect_llm()
    if llm_url:
        n_gen = int(os.getenv("BENCH_GEN_QUERIES", "60"))
        print(f"  LLM 反向生成查询集（目标 {n_gen} 条）...")
        llm_qs = llm_queries(llm_url, retriever.chunks, n_gen)
        print(f"    已生成/缓存: {len(llm_qs)} 条")
        if llm_qs:
            llm_qual = eval_quality(retriever, llm_qs, top_k=5, cand=20)
            RESULTS["quality_llm_generated"] = llm_qual
            print(f"    RRF       | Hit@5={llm_qual['rrf']['hit@5']:.3f} MRR={llm_qual['rrf']['mrr@10']:.3f}")
            print(f"    +Rerank   | Hit@5={llm_qual['rrf_rerank']['hit@5']:.3f} MRR={llm_qual['rrf_rerank']['mrr@10']:.3f}")
            print(f"    +Smart    | Hit@5={llm_qual['rrf_smart_rerank']['hit@5']:.3f} MRR={llm_qual['rrf_smart_rerank']['mrr@10']:.3f}")
    else:
        print("  [跳过] 未检测到 Bonsai LLM 服务")

    # -------------------------------------------------------------------------
    # 3. 检索延迟测试
    # -------------------------------------------------------------------------
    print("\n[3/4] 检索延迟测试...")

    # 生成现实查询变体集
    sample_data = []
    demo_file = ROOT / "data" / "evaluation" / "demo_report.json"
    if demo_file.exists():
        with open(demo_file, 'r', encoding='utf-8') as f:
            demo = json.load(f)
            for r in demo.get("results", [])[:3]:
                pred = r.get("prediction", {})
                gt = r.get("ground_truth", {})
                conv = gt.get("conversation", []) if "conversation" in gt else []
                desc = gt.get("user_description", "") if "user_description" in gt else ""
                sample_data.append({
                    "user_profile": {"description": desc},
                    "conversation": conv
                })

    variant_sets = realistic_variant_sets(sample_data)
    print(f"  查询变体集: {len(variant_sets)} 组")

    latency_res = bench_latency(retriever, variant_sets, rounds=5)
    RESULTS["latency"] = latency_res
    print(f"  优化前（逐条编码+Chroma+全量精排）:")
    print(f"    → {latency_res['old_per_request']['mean_ms']:.1f}ms/请求 (p50={latency_res['old_per_request']['p50_ms']:.1f}ms)")
    print(f"  优化后（批量编码+Faiss+条件精排）:")
    print(f"    → {latency_res['new_batch_smart_per_request']['mean_ms']:.1f}ms/请求 (p50={latency_res['new_batch_smart_per_request']['p50_ms']:.1f}ms)")
    print(f"  加速比: {latency_res['speedup_total']:.2f}x")
    print(f"  延迟下降: {latency_res['latency_drop_pct']:.1f}%")
    print(f"  现实场景精排跳过率: {latency_res['realistic_rerank_skip_rate']:.1%}")
    print(f"  精排 pair 数: {latency_res['rerank_pairs_per_request_old']:.1f} → {latency_res['rerank_pairs_per_request_new']:.1f}")

    # -------------------------------------------------------------------------
    # 4. 多级缓存测试
    # -------------------------------------------------------------------------
    print("\n[4/4] 多级缓存测试...")
    cache_res = await bench_cache()
    RESULTS["cache"] = cache_res
    print(f"  缓存未命中（RAG 完整检索）: {cache_res['miss_ms']:.2f}ms")
    print(f"  L1 内存命中: {cache_res['l1_hit_ms']:.3f}ms")
    print(f"  L3 磁盘命中: {cache_res['l3_disk_hit_ms']:.3f}ms")
    if cache_res.get("redis_available"):
        print(f"  L2 Redis 命中: {cache_res['l2_redis_hit_ms']:.3f}ms")
    else:
        print(f"  L2 Redis: 不可用")
    print(f"  L1 加速比: {cache_res['hit_speedup_vs_miss_l1']:.1f}x")

    # -------------------------------------------------------------------------
    # 总结
    # -------------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("基准测试完成")
    print("=" * 70)

    RESULTS["system_info"] = {
        "platform": platform.platform(),
        "python": sys.version,
        "num_chunks": retriever.chunks.__len__(),
        "embedding_dim": retriever.faiss_index.d if retriever.faiss_index else None,
        "device": str(retriever.embedding_model.device),
        "peak_rss_gb": peak_rss_gb(),
    }

    # 保存结果
    results_file = OUT_DIR / "results.json"
    with open(results_file, 'w', encoding='utf-8') as f:
        json.dump(RESULTS, f, ensure_ascii=False, indent=2)

    print(f"\n结果已保存到: {results_file}")
    print(f"内存峰值: {RESULTS['system_info']['peak_rss_gb']:.2f} GB")

    # 生成简单报告
    print("\n" + "=" * 70)
    print("关键指标摘要")
    print("=" * 70)
    print(f"检索质量（标题查询集）：")
    print(f"  - BM25 only:      Hit@5={title_qual['bm25']['hit@5']:.3f}")
    print(f"  - Dense only:     Hit@5={title_qual['dense']['hit@5']:.3f}")
    print(f"  - RRF 融合:        Hit@5={title_qual['rrf']['hit@5']:.3f}")
    print(f"  - +Rerank 精排:    Hit@5={title_qual['rrf_rerank']['hit@5']:.3f}")
    print(f"  - +Smart 条件精排: Hit@5={title_qual['rrf_smart_rerank']['hit@5']:.3f}")
    print(f"\n检索性能：")
    print(f"  - 优化前: {latency_res['old_per_request']['mean_ms']:.1f}ms")
    print(f"  - 优化后: {latency_res['new_batch_smart_per_request']['mean_ms']:.1f}ms")
    print(f"  - 加速比: {latency_res['speedup_total']:.2f}x")
    print(f"\n缓存效果：")
    print(f"  - 未命中: {cache_res['miss_ms']:.1f}ms")
    print(f"  - L1 命中: {cache_res['l1_hit_ms']:.2f}ms ({cache_res['hit_speedup_vs_miss_l1']:.1f}x)")
    print(f"  - L3 命中: {cache_res['l3_disk_hit_ms']:.1f}ms")


if __name__ == "__main__":
    asyncio.run(main())

