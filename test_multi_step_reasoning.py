#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试多步推理的提示词展示功能
"""

import os
import sys
sys.path.append('src')

def test_multi_step_reasoning():
    """测试多步推理功能"""
    
    print("🧪 测试多步推理的提示词展示功能")
    print("=" * 50)
    
    try:
        from search_engine.rag_tab.rag_service import RAGService
        
        # 创建一个模拟的索引服务
        class MockIndexService:
            def search(self, query, top_k=5):
                return [
                    ("doc1", 0.9, "人工智能是计算机科学的一个分支，研究如何让机器模拟人类智能"),
                    ("doc2", 0.8, "机器学习是人工智能的一个重要子领域，通过算法让计算机从数据中学习")
                ]
            
            def get_stats(self):
                return {"total_docs": 2, "total_terms": 20}
        
        mock_index = MockIndexService()
        
        # 检查环境变量
        api_key = os.environ.get("DASHSCOPE_API_KEY") or os.environ.get("OPENAI_API_KEY")
        if not api_key:
            print("⚠️ 未设置API密钥环境变量，使用模拟测试")
            return
        
        print("🌐 初始化qwen-plus服务...")
        rag_service = RAGService(
            mock_index, 
            api_type="openai",
            default_model="qwen-plus"
        )
        
        print("🔍 测试多步推理查询...")
        test_query = "什么是机器学习？它与人工智能有什么关系？"
        
        result = rag_service.rag_query(
            query=test_query,
            top_k=2,
            model="qwen-plus",
            retrieval_enabled=True,
            multi_step=True  # 开启多步推理
        )
        
        print(f"查询: {test_query}")
        print(f"最终回答: {result.get('answer', '无回答')[:200]}...")
        print(f"处理时间: {result.get('processing_time', 0):.2f}秒")
        print(f"使用模型: {result.get('model_used', 'unknown')}")
        
        # 展示推理轨迹（包含每轮提示词）
        prompt_trace = result.get('prompt_sent', '')
        if prompt_trace:
            print("\n" + "="*60)
            print("📝 完整推理轨迹（包含每轮提示词）:")
            print("="*60)
            print(prompt_trace)
        
        print("\n✅ 多步推理测试完成")
        
    except Exception as e:
        print(f"❌ 测试异常: {e}")
        import traceback
        print(f"详细错误: {traceback.format_exc()}")

if __name__ == "__main__":
    test_multi_step_reasoning()