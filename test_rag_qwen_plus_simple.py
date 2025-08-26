#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
简化版RAG服务qwen-plus测试
"""

import os
import sys
sys.path.append('src')

def test_rag_qwen_plus_simple():
    """简化版测试RAG服务的qwen-plus支持"""
    
    print("🧪 简化版测试RAG服务的qwen-plus支持")
    print("=" * 50)
    
    try:
        from search_engine.rag_tab.rag_service import RAGService
        
        # 创建一个模拟的索引服务
        class MockIndexService:
            def search(self, query, top_k=5):
                return [("doc1", 0.9, "人工智能是计算机科学的一个分支")]
            
            def get_stats(self):
                return {"total_docs": 1, "total_terms": 10}
        
        mock_index = MockIndexService()
        
        # 1. 测试Ollama服务（预期失败）
        print("\n🤖 测试Ollama服务...")
        try:
            ollama_rag = RAGService(mock_index, api_type="ollama")
            connected, status = ollama_rag.check_connection()
            print(f"Ollama连接状态: {status}")
        except Exception as e:
            print(f"❌ Ollama服务测试失败: {e}")
        
        # 2. 测试OpenAI服务（qwen-plus）
        print("\n🌐 测试OpenAI服务（qwen-plus）...")
        
        # 检查环境变量
        api_key = os.environ.get("DASHSCOPE_API_KEY") or os.environ.get("OPENAI_API_KEY")
        if not api_key:
            print("⚠️ 未设置API密钥环境变量 DASHSCOPE_API_KEY 或 OPENAI_API_KEY")
            print("请设置环境变量后重试")
            return
        
        try:
            openai_rag = RAGService(
                mock_index, 
                api_type="openai",
                default_model="qwen-plus"
            )
            
            connected, status = openai_rag.check_connection()
            print(f"OpenAI API连接状态: {status}")
            
            if connected:
                print("\n🔍 测试简单查询...")
                test_query = "什么是人工智能？"
                result = openai_rag.rag_query(
                    query=test_query,
                    top_k=3,
                    model="qwen-plus",
                    retrieval_enabled=False,  # 先测试不带检索的查询
                    multi_step=False
                )
                
                print(f"查询: {test_query}")
                print(f"回答: {result.get('answer', '无回答')[:200]}...")
                print(f"处理时间: {result.get('processing_time', 0):.2f}秒")
                print(f"使用模型: {result.get('model_used', 'unknown')}")
                
                # 测试带检索的查询
                print("\n🔍 测试带检索的查询...")
                result2 = openai_rag.rag_query(
                    query=test_query,
                    top_k=3,
                    model="qwen-plus",
                    retrieval_enabled=True,
                    multi_step=False
                )
                
                print(f"带检索回答: {result2.get('answer', '无回答')[:200]}...")
                print(f"检索文档数: {len(result2.get('retrieved_docs', []))}")
            else:
                print("❌ API连接失败，跳过查询测试")
                
        except Exception as e:
            print(f"❌ OpenAI服务测试失败: {e}")
            import traceback
            print(f"详细错误: {traceback.format_exc()}")
        
        print("\n✅ 简化测试完成")
        
    except ImportError as e:
        print(f"❌ 导入失败: {e}")
    except Exception as e:
        print(f"❌ 测试异常: {e}")

if __name__ == "__main__":
    test_rag_qwen_plus_simple()