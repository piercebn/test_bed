#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RAG服务模块
基于现有的倒排索引和TF-IDF实现检索增强生成
支持 Ollama 本地部署和 OpenAI 兼容的 API 接口
"""

import json
import re
import requests
import os
from typing import List, Dict, Tuple, Optional, Any
from datetime import datetime

# 尝试导入 OpenAI 客户端
try:
    from openai import OpenAI
    HAS_OPENAI = True
except ImportError:
    HAS_OPENAI = False
    print("⚠️ openai 包未安装，只能使用 Ollama 方式")

class RAGService:
    """RAG服务：基于倒排索引的检索增强生成"""
    
    def __init__(self, 
                 index_service, 
                 api_type: str = "ollama",
                 ollama_url: str = "http://localhost:11434",
                 api_key: Optional[str] = None,
                 base_url: Optional[str] = None,
                 default_model: Optional[str] = None):
        """
        初始化RAG服务
        
        Args:
            index_service: 索引服务实例
            api_type: API类型 ("ollama" 或 "openai")
            ollama_url: Ollama服务URL (当api_type为ollama时使用)
            api_key: API密钥 (当api_type为openai时使用)
            base_url: API基础URL (当api_type为openai时使用)
            default_model: 默认模型名称
        """
        self.index_service = index_service
        self.api_type = api_type.lower()
        self.ollama_url = ollama_url
        
        # API 配置
        if self.api_type == "openai":
            if not HAS_OPENAI:
                raise ValueError("使用 OpenAI API 需要安装 openai 包: pip install openai")
            
            self.api_key = api_key or os.environ.get("DASHSCOPE_API_KEY") or os.environ.get("OPENAI_API_KEY")
            self.base_url = base_url or os.environ.get("OPENAI_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
            
            print(f"🔑 [RAG-Config] API密钥: {self.api_key[:15] if self.api_key else 'None'}...")
            print(f"🌐 [RAG-Config] 基础URL: {self.base_url}")
            
            if not self.api_key:
                raise ValueError("使用 OpenAI API 需要设置 api_key 或环境变量 DASHSCOPE_API_KEY/OPENAI_API_KEY")
            
            # 初始化 OpenAI 客户端
            self.openai_client = OpenAI(
                api_key=self.api_key,
                base_url=self.base_url
            )
            self.default_model = default_model or os.environ.get("LLM_MODEL", "qwen-plus")
        else:
            # Ollama 配置
            self.default_model = default_model or "llama3.1:8b"
        
    def check_connection(self) -> Tuple[bool, str]:
        """检查API连接状态"""
        if self.api_type == "openai":
            return self._check_openai_connection()
        else:
            return self._check_ollama_connection()
    
    def _check_ollama_connection(self) -> Tuple[bool, str]:
        """检查Ollama连接状态"""
        try:
            response = requests.get(f"{self.ollama_url}/api/tags", timeout=5)
            if response.status_code == 200:
                models = response.json().get("models", [])
                model_names = [model["name"] for model in models]
                return True, f"✅ Ollama连接成功！\n可用模型: {', '.join(model_names)}"
            else:
                return False, f"❌ Ollama连接失败，状态码: {response.status_code}"
        except requests.exceptions.RequestException as e:
            return False, f"❌ Ollama连接失败: {str(e)}"
    
    def _check_openai_connection(self) -> Tuple[bool, str]:
        """检查OpenAI API连接状态"""
        try:
            # 尝试调用一个简单的API来测试连接
            test_messages = [{"role": "user", "content": "test"}]
            completion = self.openai_client.chat.completions.create(
                model=self.default_model,
                messages=test_messages,
                max_tokens=1,
                temperature=0
            )
            return True, f"✅ OpenAI API连接成功！\n使用模型: {self.default_model}\nAPI地址: {self.base_url}"
        except Exception as e:
            return False, f"❌ OpenAI API连接失败: {str(e)}"
    
    # 保持向后兼容
    def check_ollama_connection(self) -> Tuple[bool, str]:
        """检查Ollama连接状态（向后兼容方法）"""
        return self.check_connection()
    
    def get_available_models(self) -> List[str]:
        """获取可用的模型列表"""
        if self.api_type == "openai":
            # 返回支持的在线模型列表
            return ["qwen-plus", "qwen-turbo", "qwen-max"]
        else:
            # Ollama模型列表
            try:
                response = requests.get(f"{self.ollama_url}/api/tags", timeout=5)
                if response.status_code == 200:
                    models = response.json().get("models", [])
                    ollama_models = [model["name"] for model in models]
                    # 添加常见的本地模型选项
                    common_models = ["llama3.1:8b", "llama3.2:1b", "qwen2.5:7b", "qwen2.5-coder:latest"]
                    # 合并并去重
                    all_models = list(set(ollama_models + common_models))
                    return all_models if all_models else [self.default_model]
                else:
                    return [self.default_model]
            except:
                return [self.default_model]
    
    def retrieve_documents(self, query: str, top_k: int = 5, use_kg: bool = False, kg_weight: float = 0.3) -> List[Tuple[str, float, str]]:
        """
        使用倒排索引检索相关文档（支持知识图谱增强）
        
        Args:
            query: 查询字符串
            top_k: 返回top_k个文档
            use_kg: 是否使用知识图谱增强
            kg_weight: 知识图谱结果权重
            
        Returns:
            List[Tuple[str, float, str]]: (doc_id, score, content)
        """
        try:
            if not use_kg or not hasattr(self.index_service, 'kg_retrieval_service'):
                # 传统检索
                results = self.index_service.search(query, top_k)
                print(f"📖 传统检索到 {len(results)} 个相关文档")
                return results
            
            # 知识图谱增强检索
            return self._retrieve_documents_with_kg(query, top_k, kg_weight)
            
        except Exception as e:
            print(f"❌ 文档检索失败: {e}")
            return []
    
    def _retrieve_documents_with_kg(self, query: str, top_k: int = 5, kg_weight: float = 0.3) -> List[Tuple[str, float, str]]:
        """
        使用知识图谱增强的文档检索
        
        Args:
            query: 查询字符串
            top_k: 返回文档数量
            kg_weight: 知识图谱结果权重
            
        Returns:
            List[Tuple[str, float, str]]: 检索结果
        """
        print(f"🧠 启用知识图谱增强检索，权重: {kg_weight}")
        
        # 1. 传统倒排索引检索
        traditional_results = self.index_service.search(query, top_k * 2)
        print(f"📖 传统检索到 {len(traditional_results)} 个文档")
        
        # 2. 知识图谱检索
        kg_results = self.index_service.kg_search(query, top_k * 2)
        print(f"🕸️ 知识图谱检索到 {len(kg_results)} 个文档")
        
        # 3. 融合排序
        merged_results = self._merge_retrieval_results(traditional_results, kg_results, kg_weight, top_k)
        print(f"🔀 融合后返回 {len(merged_results)} 个文档")
        
        return merged_results
    
    def _merge_retrieval_results(self, traditional_results: List[Tuple[str, float, str]], 
                               kg_results: List[Tuple[str, float, str]], 
                               kg_weight: float, top_k: int) -> List[Tuple[str, float, str]]:
        """
        融合传统检索和知识图谱检索结果
        
        Args:
            traditional_results: 传统检索结果
            kg_results: 知识图谱检索结果
            kg_weight: 知识图谱权重
            top_k: 返回结果数量
            
        Returns:
            List[Tuple[str, float, str]]: 融合后的结果
        """
        # 构建文档分数字典
        doc_scores = {}
        doc_contents = {}
        doc_reasons = {}
        
        # 处理传统检索结果
        for doc_id, score, content in traditional_results:
            doc_scores[doc_id] = score * (1 - kg_weight)
            doc_contents[doc_id] = content
            doc_reasons[doc_id] = ["TF-IDF匹配"]
        
        # 处理知识图谱结果
        for doc_id, score, reason in kg_results:
            if doc_id in doc_scores:
                # 文档已存在，累加分数
                doc_scores[doc_id] += score * kg_weight
                doc_reasons[doc_id].append(f"知识图谱: {reason}")
            else:
                # 新文档，获取内容
                content = self.index_service.get_document(doc_id)
                if content:
                    doc_scores[doc_id] = score * kg_weight
                    doc_contents[doc_id] = content
                    doc_reasons[doc_id] = [f"知识图谱: {reason}"]
        
        # 排序并返回
        sorted_docs = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)
        
        results = []
        for doc_id, final_score in sorted_docs[:top_k]:
            content = doc_contents.get(doc_id, "")
            reason_text = "; ".join(doc_reasons.get(doc_id, []))
            # 在内容末尾添加检索原因说明
            enhanced_content = f"{content}\n\n[检索原因: {reason_text}]"
            results.append((doc_id, final_score, enhanced_content))
        
        return results
    
    def _build_enhanced_context(self, retrieved_docs: List[Tuple[str, float, str]], query: str) -> str:
        """
        使用知识图谱增强的上下文构建
        
        Args:
            retrieved_docs: 检索到的文档列表
            query: 原始查询
            
        Returns:
            str: 增强后的上下文
        """
        context_parts = []
        
        # 1. 传统文档上下文
        for i, (doc_id, score, content) in enumerate(retrieved_docs, 1):
            context_parts.append(f"文档{i} (ID: {doc_id}, 相关度: {score:.4f}):\n{content}")
        
        # 2. 知识图谱补充信息
        try:
            if hasattr(self.index_service, 'kg_retrieval_service'):
                kg = self.index_service.kg_retrieval_service.knowledge_graph
                print(f"🧠 [KG-Context] 开始构建知识图谱上下文，查询: {query}")
                
                entities = kg.search_entities(query, limit=5)
                print(f"🧠 [KG-Context] 找到 {len(entities)} 个相关实体")
                
                if entities:
                    kg_context = "\n=== 🧠 相关知识图谱信息 ===\n"
                    for entity_info in entities[:3]:
                        entity = entity_info["entity"]
                        entity_type = entity_info.get('type', 'unknown')
                        score = entity_info.get('score', 0.0)
                        
                        print(f"🧠 [KG-Context] 处理实体: {entity} ({entity_type})")
                        
                        entity_desc = f"• **{entity}** ({entity_type}, 相关度: {score:.3f})"
                        
                        # 添加描述信息
                        if entity_info.get('description'):
                            entity_desc += f"\n  描述: {entity_info['description']}"
                        
                        # 添加关系信息
                        try:
                            relations = kg.get_entity_relations(entity)
                            if relations and relations.get('outgoing'):
                                rel_info = []
                                for rel in relations['outgoing'][:3]:
                                    rel_info.append(f"{rel['predicate']} → {rel['target']}")
                                if rel_info:
                                    entity_desc += f"\n  关系: {'; '.join(rel_info)}"
                        except Exception as rel_e:
                            print(f"🧠 [KG-Context] 获取关系失败: {rel_e}")
                        
                        kg_context += entity_desc + "\n\n"
                    
                    kg_context += "=== 知识图谱信息结束 ===\n"
                    context_parts.append(kg_context)
                    print(f"✅ [KG-Context] 知识图谱上下文构建成功，长度: {len(kg_context)}")
                else:
                    # 即使没有找到实体，也添加一个说明
                    kg_context = f"\n=== 🧠 知识图谱分析 ===\n• 未找到与'{query}'直接相关的实体\n• 系统将基于传统检索结果回答\n=== 知识图谱分析结束 ===\n"
                    context_parts.append(kg_context)
                    print(f"⚠️ [KG-Context] 未找到相关实体，添加说明信息")
            else:
                print(f"❌ [KG-Context] 知识图谱未初始化")
        except Exception as e:
            print(f"❌ [KG-Context] 构建知识图谱上下文失败: {e}")
            import traceback
            traceback.print_exc()
            # 添加错误信息到上下文
            error_context = f"\n=== 🧠 知识图谱状态 ===\n• 知识图谱处理出现异常: {str(e)}\n=== 知识图谱状态结束 ===\n"
            context_parts.append(error_context)
        
        return "\n\n".join(context_parts)
    
    def generate_answer(self, query: str, context: str, model: Optional[str] = None) -> str:
        """
        生成回答
        
        Args:
            query: 用户查询
            context: 检索到的上下文
            model: 使用的模型名称
            
        Returns:
            str: 生成的回答
        """
        if model is None:
            model = self.default_model
            
        # 构建提示词
        prompt = f"""基于以下上下文信息，回答用户的问题。如果上下文中没有相关信息，请说明无法根据提供的信息回答。

上下文信息：
{context}

用户问题：{query}

请用中文回答："""
        
        # 根据API类型调用不同的接口
        if self.api_type == "openai":
            return self._call_openai_api(prompt, model)
        else:
            return self._call_ollama_api(prompt, model)
    
    def _call_ollama_api(self, prompt: str, model: str) -> str:
        """调用Ollama API"""
        try:
            response = requests.post(
                f"{self.ollama_url}/api/generate",
                json={
                    "model": model,
                    "prompt": prompt,
                    "stream": False
                },
                timeout=30
            )
            
            if response.status_code == 200:
                result = response.json()
                return result.get("response", "生成回答失败")
            else:
                return f"❌ 生成回答失败，状态码: {response.status_code}"
                
        except requests.exceptions.RequestException as e:
            return f"❌ 调用Ollama失败: {str(e)}"
    
    def _call_openai_api(self, prompt: str, model: str) -> str:
        """调用OpenAI兼容API"""
        try:
            messages = [
                {"role": "user", "content": prompt}
            ]
            
            completion = self.openai_client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=0.2,
                stream=False
            )
            
            return completion.choices[0].message.content
            
        except Exception as e:
            error_msg = f"OpenAI API调用异常: {str(e)}"
            print(f"❌ [RAG] {error_msg}")
            return f"ERROR: {error_msg}"
    
    def generate_answer_with_prompt(self, prompt: str, model: Optional[str] = None) -> str:
        """
        直接使用提示词生成回答
        
        Args:
            prompt: 完整的提示词
            model: 使用的模型名称
            
        Returns:
            str: 生成的回答
        """
        if model is None:
            model = self.default_model
            
        # 根据API类型调用不同的接口
        if self.api_type == "openai":
            return self._call_openai_api(prompt, model)
        else:
            return self._call_ollama_api(prompt, model)
    
    def _react_reasoning(self, query: str, model: Optional[str], retrieval_enabled: bool, top_k: int = 5, max_steps: int = 5, use_kg: bool = False, kg_weight: float = 0.3) -> Tuple[str, str]:
        """
        ReAct风格多步推理：Thought -> Action(SEARCH/FINISH) -> Observation，循环直到FINISH或步数上限。
        返回 (final_answer, trace_text)
        """
        if model is None:
            model = self.default_model
        
        trace_lines: List[str] = []
        observations: List[str] = []

        tool_desc = (
            "你可以使用一个工具：SEARCH(\"查询词\")，它会返回与查询词最相关的文档片段列表。"
        )
        format_instructions = (
            "每轮请严格输出以下格式中的一行Action，便于解析：\n"
            "Thought: <你的简短思考>\n"
            "Action: SEARCH(\"<查询词>\") 或 Action: FINISH(\"<最终答案>\")\n"
            "不要输出其他多余内容。"
        )

        search_pattern = re.compile(r"Action:\s*SEARCH\(\"([\s\S]*?)\"\)")
        finish_pattern = re.compile(r"Action:\s*FINISH\(\"([\s\S]*?)\"\)")

        scratchpad = ""
        for step in range(1, max_steps + 1):
            prompt = (
                f"你是一个会逐步思考并合理使用工具的助手。\n"
                f"用户问题：{query}\n\n"
                f"工具说明：{tool_desc}\n"
                f"注意：{'当前禁止使用SEARCH工具。' if not retrieval_enabled else '可以使用SEARCH工具。'}\n\n"
                f"历史推理：\n{scratchpad}\n\n"
                f"请开始第{step}步。\n{format_instructions}"
            )
            
            # 记录发送的提示词
            trace_lines.append(f"=== Step {step} 发送的提示词 ===")
            trace_lines.append(prompt)
            trace_lines.append("=" * 50)
            
            try:
                if self.api_type == "openai":
                    text = self._call_openai_api(prompt, model)
                    if text.startswith("ERROR:"):
                        trace_lines.append(f"系统: 模型调用失败 {text}")
                        break
                    text = text.strip()
                else:
                    resp = requests.post(
                        f"{self.ollama_url}/api/generate",
                        json={"model": model, "prompt": prompt, "stream": False},
                        timeout=60
                    )
                    if resp.status_code != 200:
                        trace_lines.append(f"系统: 模型调用失败，状态码 {resp.status_code}")
                        break
                    text = resp.json().get("response", "").strip()
            except requests.exceptions.RequestException as e:
                trace_lines.append(f"系统: 模型调用异常 {str(e)}")
                break

            # 记录模型输出
            trace_lines.append(f"=== Step {step} 模型响应 ===")
            trace_lines.append(text)
            trace_lines.append("=" * 50)

            # 解析动作
            finish_match = finish_pattern.search(text)
            if finish_match:
                final_answer = finish_match.group(1)
                trace_lines.append("Action: FINISH")
                return final_answer, "\n\n".join(trace_lines)

            search_match = search_pattern.search(text)
            if search_match:
                search_query = search_match.group(1).strip()
                if retrieval_enabled:
                    # 执行检索（支持知识图谱增强）
                    kg_available = hasattr(self.index_service, 'kg_retrieval_service') and self.index_service.kg_retrieval_service.knowledge_graph.graph.number_of_nodes() > 0
                    final_use_kg = use_kg and kg_available  # 只有用户启用且知识图谱可用时才使用
                    docs = self.retrieve_documents(search_query, top_k=top_k, use_kg=final_use_kg, kg_weight=kg_weight)
                    
                    if not docs:
                        observation = "未检索到相关文档。"
                    else:
                        # 取前5条文档，确保包含核心定义文档
                        obs_parts = []
                        for i, (doc_id, score, content) in enumerate(docs[:5], 1):
                            # 智能截断：保留文档开头和检索原因信息
                            reason_info = ""
                            main_content = content
                            
                            # 检查是否包含检索原因信息
                            if "[检索原因:" in content:
                                parts = content.split("[检索原因:", 1)
                                main_content = parts[0]
                                reason_info = "[检索原因:" + parts[1]
                            
                            # 截断主要内容，但保留检索原因
                            if len(main_content) > 300:
                                snippet = main_content[:300] + "..."
                            else:
                                snippet = main_content
                                
                            # 添加检索原因信息
                            if reason_info:
                                snippet += "\n" + reason_info
                                
                            obs_parts.append(f"[{i}] id={doc_id} score={score:.4f} snippet={snippet}")
                        observation = "\n".join(obs_parts)
                    observations.append(observation)
                    trace_lines.append(f"Observation:\n{observation}")
                    scratchpad += f"Thought/Action(SEARCH): {search_query}\nObservation: {observation}\n\n"
                    continue
                else:
                    observation = "SEARCH工具被禁用。请直接FINISH。"
                    observations.append(observation)
                    trace_lines.append(f"Observation:\n{observation}")
                    scratchpad += f"Action(SEARCH被拒): {search_query}\nObservation: {observation}\n\n"
                    continue

            # 若无法解析动作，提示并继续下一步
            notice = "未解析到有效的Action，请按格式输出。"
            trace_lines.append(f"系统: {notice}")
            scratchpad += f"系统提示: {notice}\n\n"

        # 未显式FINISH时，尝试让模型基于观察做最终总结
        summary_context = "\n\n".join(observations[-3:]) if observations else ""
        final_prompt = (
            f"请基于以下观察与你已有的推理，给出问题的最终中文答案。若观察为空，请直接根据常识作答。\n\n"
            f"问题：{query}\n\n"
            f"观察：\n{summary_context}\n\n"
            f"请直接输出答案，不要再输出思维过程。"
        )
        
        # 记录最终总结的提示词
        trace_lines.append("=== 最终总结提示词 ===")
        trace_lines.append(final_prompt)
        trace_lines.append("=" * 50)
        
        try:
            if self.api_type == "openai":
                answer = self._call_openai_api(final_prompt, model)
                if answer.startswith("ERROR:"):
                    answer = f"❌ 多步推理总结失败: {answer}"
            else:
                final_resp = requests.post(
                    f"{self.ollama_url}/api/generate",
                    json={"model": model, "prompt": final_prompt, "stream": False},
                    timeout=60
                )
                if final_resp.status_code != 200:
                    answer = f"❌ 多步推理总结失败，状态码: {final_resp.status_code}"
                else:
                    answer = final_resp.json().get("response", "生成回答失败")
        except requests.exceptions.RequestException as e:
            answer = f"❌ 调用API失败: {str(e)}"
        
        # 记录最终答案
        trace_lines.append("=== 最终总结响应 ===")
        trace_lines.append(answer)
        trace_lines.append("=" * 50)
        trace_lines.append("系统: 未检测到FINISH，已进行自动总结。")
        return answer, "\n\n".join(trace_lines)

    def rag_query(self, query: str, top_k: int = 5, model: Optional[str] = None, retrieval_enabled: bool = True, multi_step: bool = False, use_kg: bool = False, kg_weight: float = 0.3) -> Dict[str, Any]:
        """
        执行RAG查询
        
        Args:
            query: 用户查询
            top_k: 检索文档数量
            model: 使用的模型
            retrieval_enabled: 是否开启检索增强
            multi_step: 是否开启多步推理
            use_kg: 是否使用知识图谱增强
            kg_weight: 知识图谱权重
            
        Returns:
            Dict: 包含检索结果和生成答案的字典
        """
        start_time = datetime.now()
        
        # 如果关闭检索与多步推理，则直接问 LLM（无上下文直连）
        if not retrieval_enabled and not multi_step:
            direct_prompt = f"请用中文回答用户问题：\n\n问题：{query}"
            answer = self.generate_answer_with_prompt(direct_prompt, model)
            return {
                "query": query,
                "retrieved_docs": [],
                "context": "",
                "answer": answer,
                "processing_time": (datetime.now() - start_time).total_seconds(),
                "model_used": model or self.default_model,
                "prompt_sent": direct_prompt
            }

        # 1) 若开启检索，先检索并构建上下文；否则上下文为空
        retrieved_docs = []
        context = ""
        if retrieval_enabled:
            # 使用传入的知识图谱开关参数，并检查知识图谱是否真正可用
            kg_available = hasattr(self.index_service, 'kg_retrieval_service') and self.index_service.kg_retrieval_service.knowledge_graph.graph.number_of_nodes() > 0
            final_use_kg = use_kg and kg_available  # 只有用户启用且知识图谱可用时才使用
            
            retrieved_docs = self.retrieve_documents(query, top_k, use_kg=final_use_kg, kg_weight=kg_weight)
            
            # 即使未检索到文档，也继续，让模型直接回答或多步推理
            if retrieved_docs:
                if final_use_kg:
                    # 使用知识图谱增强的上下文构建
                    context = self._build_enhanced_context(retrieved_docs, query)
                else:
                    # 传统上下文构建
                    context_parts = []
                    for i, (doc_id, score, content) in enumerate(retrieved_docs, 1):
                        context_parts.append(f"文档{i} (ID: {doc_id}, 相关度: {score:.4f}):\n{content}")
                    context = "\n\n".join(context_parts)

        # 2) 生成回答：多步推理优先，否则普通单步回答
        if multi_step:
            answer, trace_text = self._react_reasoning(
                query=query,
                model=model,
                retrieval_enabled=retrieval_enabled,
                top_k=top_k,
                use_kg=use_kg,
                kg_weight=kg_weight
            )
            prompt_used = trace_text  # 将完整推理轨迹回显
        else:
            # 构建标准提示
            prompt = f"""基于以下上下文信息，回答用户的问题。如果上下文中没有相关信息，请说明无法根据提供的信息回答。
            
上下文信息：
{context}
            
用户问题：{query}
            
请用中文回答："""
            answer = self.generate_answer_with_prompt(prompt, model)
            prompt_used = prompt
        
        processing_time = (datetime.now() - start_time).total_seconds()
        
        return {
            "query": query,
            "retrieved_docs": retrieved_docs,
            "context": context,
            "answer": answer,
            "processing_time": processing_time,
            "model_used": model or self.default_model,
            "prompt_sent": prompt_used if prompt_used is not None else "多步推理（内部多提示）"
        }
    
    def get_stats(self) -> Dict[str, Any]:
        """获取RAG服务统计信息"""
        index_stats = self.index_service.get_stats()
        api_connected, api_status = self.check_connection()
        
        stats = {
            "api_type": self.api_type,
            "api_connected": api_connected,
            "api_status": api_status,
            "available_models": self.get_available_models(),
            "default_model": self.default_model,
            "index_stats": index_stats
        }
        
        if self.api_type == "ollama":
            stats["ollama_url"] = self.ollama_url
        else:
            stats["base_url"] = self.base_url
            stats["has_api_key"] = bool(self.api_key)
        
        return stats
