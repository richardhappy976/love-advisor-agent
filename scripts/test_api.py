"""测试 API 服务"""

import httpx
import asyncio
from datetime import datetime
import json


async def test_consultation():
    """测试咨询接口"""

    # 构造请求
    request_data = {
        "username": "test_user",
        "conversation": [
            {
                "sender": "对方",
                "time": "2024-10-20T14:23:00",
                "content": "在吗",
                "message_type": "text"
            },
            {
                "sender": "本人",
                "time": "2024-10-20T17:05:00",
                "content": "在的",
                "message_type": "text",
                "reply_delay_seconds": 10920
            },
            {
                "sender": "对方",
                "time": "2024-10-20T17:06:00",
                "content": "哦",
                "message_type": "text",
                "reply_delay_seconds": 60
            }
        ],
        "user_description": "认识两周，最近回复变慢了"
    }

    # 发送请求
    async with httpx.AsyncClient(timeout=120.0) as client:
        print("发送咨询请求...")
        response = await client.post(
            "http://127.0.0.1:8000/api/v1/consult",
            json=request_data
        )

        if response.status_code == 200:
            result = response.json()

            print("\n" + "=" * 60)
            print("咨询结果")
            print("=" * 60)

            # 分析结果
            print(f"\n窗口状态: {result['window_status'].get('type', '未知')}")
            print(f"关系阶段: {result['relationship_stage']}")

            print(f"\n关键洞察:")
            for insight in result.get('key_insights', []):
                print(f"  - {insight}")

            # 策略建议
            print(f"\n推荐策略: {result['recommended_strategy']}")
            print(f"\n策略详情:")

            for strategy in result.get('strategies', []):
                print(f"\n【{strategy['version_name']}】")
                print(f"核心策略: {strategy['core_strategy']}")
                print(f"风险等级: {strategy['risk_level']}")
                print(f"\n具体行动:")
                for action in strategy.get('specific_actions', []):
                    print(f"  - {action}")
                print(f"\n预期结果: {strategy['expected_outcome']}")

            # 知识来源
            if result.get('knowledge_sources'):
                print(f"\n知识来源:")
                for source in result['knowledge_sources'][:3]:
                    print(f"  - {source.get('source', '未知')}")

            print("\n" + "=" * 60)
        else:
            print(f"请求失败: {response.status_code}")
            print(response.text)


async def test_health():
    """测试健康检查"""
    async with httpx.AsyncClient() as client:
        response = await client.get("http://127.0.0.1:8000/health")
        print("健康检查:", response.json())


async def test_search():
    """测试知识搜索"""
    async with httpx.AsyncClient(timeout=30.0) as client:
        response = await client.get(
            "http://127.0.0.1:8000/api/v1/search",
            params={"query": "废物测试", "top_k": 3}
        )

        if response.status_code == 200:
            result = response.json()
            print(f"\n搜索结果 (共 {result['total']} 条):")
            for i, r in enumerate(result['results'], 1):
                print(f"\n[{i}] {r.get('source', '未知')}")
                print(f"    内容: {r.get('content', '')[:100]}...")
        else:
            print(f"搜索失败: {response.status_code}")


async def main():
    """主函数"""
    import sys

    if len(sys.argv) > 1:
        test_type = sys.argv[1]
    else:
        test_type = "consult"

    if test_type == "health":
        await test_health()
    elif test_type == "search":
        await test_search()
    else:
        await test_consultation()


if __name__ == "__main__":
    asyncio.run(main())
