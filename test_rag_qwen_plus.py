#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试RAG服务的qwen-plus支持
"""

import os
import sys
sys.path.append('src')

from search_engine.index_tab.index_service import InvertedIndexService
from search_engine.rag_tab.rag_service import RAGService

def test_rag_qwen_plus():
    """测试RAG服务的qwen-plus支持"""
    
    print("🧪 测试RAG服务的qwen-plus支持")
    print("=" * 50)
    
    # 1. 初始化索引服务
    print("📚 初始化索引服务...")
    index_service = InvertedIndexService()
    
    # 2. 测试Ollama服务
    print("\n🤖 测试Ollama服务...")
    try:
        ollama_rag = RAGService(index_service, api_type="ollama")
        connected, status = ollama_rag.check_connection()
        print(f"Ollama连接状态: {status}")
        print(f"可用模型: {ollama_rag.get_available_models()}")
    except Exception as e:
        print(f"❌ Ollama服务测试失败: {e}")
    
    # 3. 测试OpenAI服务（qwen-plus）
    print("\n🌐 测试OpenAI服务（qwen-plus）...")
    try:
        # 检查环境变量
        api_key = os.environ.get("DASHSCOPE_API_KEY") or os.environ.get("OPENAI_API_KEY")
        if not api_key:
            print("⚠️ 未设置API密钥环境变量 DASHSCOPE_API_KEY 或 OPENAI_API_KEY")
            print("请设置环境变量后重试")
            return
        
        openai_rag = RAGService(
            index_service, 
            api_type="openai",
            default_model="qwen-plus"
        )
        
        connected, status = openai_rag.check_connection()
        print(f"OpenAI API连接状态: {status}")
        print(f"可用模型: {openai_rag.get_available_models()}")
        
        # 4. 测试简单查询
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
        
    except Exception as e:
        print(f"❌ OpenAI服务测试失败: {e}")
        import traceback
        print(f"详细错误: {traceback.format_exc()}")
    
    print("\n✅ 测试完成")

if __name__ == "__main__":
    test_rag_qwen_plus()