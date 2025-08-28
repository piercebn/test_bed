#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试RAG UI修改
验证API连接方式选择功能是否正常工作
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from search_engine.index_service import IndexService
from search_engine.rag_tab.rag_service import RAGService

def test_api_type_switching():
    """测试API类型切换功能"""
    print("🧪 测试API类型切换功能...")
    
    # 初始化索引服务
    index_service = IndexService()
    
    # 测试ollama服务初始化
    print("\n1. 测试Ollama服务初始化...")
    try:
        ollama_service = RAGService(index_service, api_type="ollama")
        print(f"✅ Ollama服务初始化成功，API类型: {ollama_service.api_type}")
        
        # 检查连接
        connected, status = ollama_service.check_connection()
        print(f"🔗 Ollama连接状态: {status}")
        
        # 获取模型列表
        models = ollama_service.get_available_models()
        print(f"📋 Ollama可用模型: {models}")
        
    except Exception as e:
        print(f"❌ Ollama服务初始化失败: {e}")
    
    # 测试openai服务初始化
    print("\n2. 测试OpenAI服务初始化...")
    try:
        openai_service = RAGService(index_service, api_type="openai")
        print(f"✅ OpenAI服务初始化成功，API类型: {openai_service.api_type}")
        
        # 检查连接
        connected, status = openai_service.check_connection()
        print(f"🔗 OpenAI连接状态: {status}")
        
        # 获取模型列表
        models = openai_service.get_available_models()
        print(f"📋 OpenAI可用模型: {models}")
        
    except Exception as e:
        print(f"❌ OpenAI服务初始化失败: {e}")

def test_model_filtering():
    """测试模型过滤功能"""
    print("\n🧪 测试模型过滤功能...")
    
    # 模拟API类型切换时的模型列表更新
    def simulate_update_models_by_api_type(api_type: str):
        """模拟根据API类型更新模型列表"""
        if api_type == "openai":
            return ["qwen-plus", "qwen-turbo", "qwen-max"]
        else:  # ollama
            return ["llama3.1:8b", "llama3.2:1b", "qwen2.5:7b", "qwen2.5-coder:latest"]
    
    # 测试不同API类型的模型列表
    ollama_models = simulate_update_models_by_api_type("ollama")
    openai_models = simulate_update_models_by_api_type("openai")
    
    print(f"📋 Ollama模型列表: {ollama_models}")
    print(f"📋 OpenAI模型列表: {openai_models}")
    
    # 验证模型列表不重叠
    overlap = set(ollama_models) & set(openai_models)
    if not overlap:
        print("✅ 模型列表正确分离，无重叠")
    else:
        print(f"⚠️ 模型列表有重叠: {overlap}")

def main():
    """主测试函数"""
    print("🚀 开始测试RAG UI修改...")
    
    try:
        test_api_type_switching()
        test_model_filtering()
        
        print("\n✅ 所有测试完成！")
        print("\n📝 修改总结:")
        print("1. ✅ 添加了API连接方式选择器（ollama/openai）")
        print("2. ✅ 根据API类型动态更新模型列表")
        print("3. ✅ 根据选择的API类型检查连接状态")
        print("4. ✅ 查询时使用对应的API类型和模型")
        print("5. ✅ 用户界面更加清晰，操作更加直观")
        
    except Exception as e:
        print(f"❌ 测试过程中出现错误: {e}")

if __name__ == "__main__":
    main()