#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RAG标签页UI实现
"""

import gradio as gr
import json
import os
from typing import Dict, Any, Tuple, List
from .rag_service import RAGService

def build_rag_tab(index_service):
    """构建RAG标签页"""
    
    # 初始化RAG服务 - 默认使用ollama
    rag_service = RAGService(index_service, api_type="ollama")
    
    # 用于动态切换API类型的服务实例
    current_rag_service = {"service": rag_service}
    
    with gr.Column():
        gr.Markdown("""
        # 🤖 上下文工程
        
        支持三种模式：直连LLM / 检索增强（RAG）/ 多步推理（ReAct）。
        """)
        
        # 1. API连接方式选择和状态检查
        with gr.Row():
            with gr.Column(scale=1):
                api_type_radio = gr.Radio(
                    choices=["ollama", "openai"],
                    value="ollama",
                    label="API连接方式",
                    info="选择使用本地Ollama还是在线OpenAI兼容API"
                )
            with gr.Column(scale=2):
                check_connection_btn = gr.Button("🔍 检查API连接", variant="secondary")
                connection_status = gr.Textbox(
                    label="连接状态",
                    value="点击检查连接状态",
                    interactive=False
                )
        
        # 2. 查询界面
        with gr.Row():
            with gr.Column(scale=2):
                query_input = gr.Textbox(
                    label="输入您的问题",
                    placeholder="例如：什么是机器学习？",
                    lines=2
                )
                
                with gr.Row():
                    top_k_slider = gr.Slider(
                        minimum=1,
                        maximum=10,
                        value=5,
                        step=1,
                        label="检索文档数量"
                    )
                    
                    model_dropdown = gr.Dropdown(
                        choices=["llama3.1:8b", "llama3.2:1b", "qwen2.5:7b", "qwen2.5-coder:latest", "qwen-plus", "qwen-turbo", "qwen-max"],
                        value="llama3.1:8b",
                        label="选择模型"
                    )

                with gr.Row():
                    retrieval_enabled = gr.Checkbox(
                        label="开启检索增强 (RAG)",
                        value=True
                    )
                    multi_step_enabled = gr.Checkbox(
                        label="开启多步推理",
                        value=False
                    )
                
                with gr.Row():
                    kg_enabled = gr.Checkbox(
                        label="启用知识图谱增强",
                        value=True,
                        info="使用知识图谱补充检索结果"
                    )
                    kg_weight_slider = gr.Slider(
                        minimum=0.0,
                        maximum=1.0,
                        value=0.3,
                        step=0.1,
                        label="知识图谱权重",
                        info="知识图谱结果在最终排序中的权重"
                    )
                
                rag_query_btn = gr.Button("🚀 执行查询", variant="primary")
                
            with gr.Column(scale=1):
                gr.Markdown("### 📊 系统状态")
                stats_display = gr.JSON(label="上下文工程服务状态")
        
        # 3. 结果展示
        with gr.Row():
            with gr.Column():
                gr.Markdown("### 📝 生成回答")
                answer_output = gr.Textbox(
                    label="回答",
                    lines=10,
                    max_lines=15,
                    interactive=False,
                    show_copy_button=True
                )
                
                processing_info = gr.Textbox(
                    label="处理信息",
                    lines=4,
                    max_lines=8,
                    interactive=False,
                    show_copy_button=True
                )
        
        # 4. 提示词展示
        with gr.Row():
            with gr.Column():
                gr.Markdown("### 📝 提示词/推理轨迹")
                prompt_display = gr.Textbox(
                    label="完整提示词或推理轨迹",
                    lines=20,
                    max_lines=30,
                    interactive=False,
                    placeholder="执行查询后，这里显示发送给LLM的提示词或ReAct推理轨迹",
                    show_copy_button=True,
                    autoscroll=False
                )
        
        # 5. 检索详情
        with gr.Row():
            with gr.Column():
                gr.Markdown("### 🔍 检索结果详情")
                retrieved_docs = gr.DataFrame(
                    headers=["文档ID", "相关度分数", "文档内容"],
                    label="检索到的文档",
                    interactive=False
                )
                
                context_output = gr.Textbox(
                    label="构建的上下文",
                    lines=12,
                    max_lines=20,
                    interactive=False,
                    show_copy_button=True
                )
    
    # 事件处理函数
    def update_models_by_api_type(api_type: str):
        """根据API类型更新模型列表"""
        if api_type == "openai":
            return gr.Dropdown(
                choices=["qwen-plus", "qwen-turbo", "qwen-max"],
                value="qwen-plus",
                label="选择模型"
            )
        else:  # ollama
            try:
                ollama_service = RAGService(index_service, api_type="ollama")
                models = ollama_service.get_available_models()
                return gr.Dropdown(
                    choices=models,
                    value=models[0] if models else "llama3.1:8b",
                    label="选择模型"
                )
            except:
                return gr.Dropdown(
                    choices=["llama3.1:8b", "llama3.2:1b", "qwen2.5:7b", "qwen2.5-coder:latest"],
                    value="llama3.1:8b",
                    label="选择模型"
                )
    
    def check_connection_by_type(api_type: str):
        """根据API类型检查连接"""
        try:
            if api_type == "openai":
                temp_service = RAGService(index_service, api_type="openai")
            else:
                temp_service = RAGService(index_service, api_type="ollama")
            
            connected, status = temp_service.check_connection()
            
            # 更新当前服务实例
            current_rag_service["service"] = temp_service
            
            return status
        except Exception as e:
            return f"❌ 初始化{api_type}服务失败: {str(e)}"
    
    def get_rag_service_for_model(model: str, api_type: str):
        """根据模型选择和API类型获取对应的RAG服务"""
        try:
            if api_type == "openai":
                return RAGService(
                    index_service, 
                    api_type="openai",
                    default_model=model
                )
            else:
                return RAGService(index_service, api_type="ollama")
        except Exception as e:
            print(f"❌ 初始化{api_type}服务失败: {e}")
            # 降级到当前服务
            return current_rag_service["service"]
    
    def get_rag_stats():
        """获取RAG服务统计信息"""
        return current_rag_service["service"].get_stats()
    
    def process_rag_query(query: str, top_k: int, model: str, retrieval_enabled_flag: bool, multi_step_flag: bool, api_type: str, kg_enabled_flag: bool, kg_weight: float):
        """处理RAG查询（带API类型选择和知识图谱增强）"""
        if not query.strip():
            return (
                "请输入您的问题",
                "未处理",
                [],
                "",
                ""
            )
        
        try:
            # 根据API类型和模型获取对应的RAG服务
            selected_rag_service = get_rag_service_for_model(model, api_type)
            
            # 更新当前服务实例
            current_rag_service["service"] = selected_rag_service
            
            print(f"🤖 [RAG-Query] 使用模型: {model}")
            print(f"🔧 [RAG-Query] API类型: {selected_rag_service.api_type}")
            print(f"🧠 [RAG-Query] 知识图谱增强: {kg_enabled_flag}, 权重: {kg_weight}")
            
            # 临时修改检索方法以支持知识图谱参数
            original_retrieve = selected_rag_service.retrieve_documents
            def enhanced_retrieve(query, top_k, use_kg=None, kg_weight_param=None, **kwargs):
                # 使用界面设置的参数，如果调用时没有指定的话
                final_use_kg = use_kg if use_kg is not None else kg_enabled_flag
                final_kg_weight = kg_weight_param if kg_weight_param is not None else kg_weight
                
                # 如果RAG服务支持知识图谱增强，使用增强方法
                if hasattr(selected_rag_service, 'retrieve_documents_with_kg') and final_use_kg:
                    return selected_rag_service.retrieve_documents_with_kg(
                        query, top_k, use_kg=final_use_kg, kg_weight=final_kg_weight
                    )
                else:
                    # 否则使用传统检索方法，但要调用原始方法并传递所有参数
                    return original_retrieve(query, top_k, use_kg=final_use_kg, kg_weight=final_kg_weight)
            selected_rag_service.retrieve_documents = enhanced_retrieve
            
            # 执行RAG查询（带开关）
            result = selected_rag_service.rag_query(
                query=query,
                top_k=top_k,
                model=model,
                retrieval_enabled=retrieval_enabled_flag,
                multi_step=multi_step_flag,
                use_kg=kg_enabled_flag,
                kg_weight=kg_weight
            )
            
            # 恢复原始方法
            selected_rag_service.retrieve_documents = original_retrieve
            
            # 构建检索结果表格
            retrieved_table = []
            for doc_id, score, content in result.get("retrieved_docs", []):
                # 截断内容以适应表格显示
                truncated_content = content[:100] + "..." if len(content) > 100 else content
                retrieved_table.append([doc_id, f"{score:.4f}", truncated_content])
            
            # 构建处理信息
            api_info = f"API类型: {selected_rag_service.api_type}"
            kg_info = f"知识图谱: {'启用' if kg_enabled_flag else '禁用'}"
            if kg_enabled_flag:
                kg_info += f" (权重: {kg_weight})"
            
            processing_info = f"""处理时间: {result.get('processing_time', 0):.2f}秒
使用模型: {result.get('model_used', 'unknown')}
{api_info}
{kg_info}
检索文档数: {len(result.get('retrieved_docs', []))}"""
            
            return (
                result.get("answer", "生成回答失败"),
                processing_info,
                retrieved_table,
                result.get("context", ""),
                result.get("prompt_sent", "")
            )
            
        except Exception as e:
            error_msg = f"❌ 查询处理失败: {str(e)}"
            print(f"❌ [RAG-Query] {error_msg}")
            return (
                error_msg,
                "处理失败",
                [],
                "",
                ""
            )
    
    # 绑定事件
    # API类型变化时更新模型列表
    api_type_radio.change(
        fn=update_models_by_api_type,
        inputs=[api_type_radio],
        outputs=[model_dropdown]
    )
    
    # 检查连接时使用选择的API类型
    check_connection_btn.click(
        fn=check_connection_by_type,
        inputs=[api_type_radio],
        outputs=[connection_status]
    )
    
    # 执行查询时传入API类型和知识图谱参数
    rag_query_btn.click(
        fn=process_rag_query,
        inputs=[query_input, top_k_slider, model_dropdown, retrieval_enabled, multi_step_enabled, api_type_radio, kg_enabled, kg_weight_slider],
        outputs=[answer_output, processing_info, retrieved_docs, context_output, prompt_display]
    )
    
    # 页面加载时获取统计信息
    stats_display.value = get_rag_stats()
    
    return gr.Column() 