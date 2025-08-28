# RAG界面API连接方式选择功能指南

## 概述

本指南介绍了RAG（检索增强生成）标签页中新增的API连接方式选择功能，该功能允许用户在本地Ollama和在线OpenAI兼容API之间进行切换。

## 功能特性

### 1. API连接方式选择器
- **位置**: 连接状态检查区域的左侧
- **选项**: 
  - `ollama`: 本地Ollama服务
  - `openai`: 在线OpenAI兼容API（如通义千问）
- **默认值**: `ollama`

### 2. 动态模型列表更新
根据选择的API类型，模型下拉框会自动更新：

#### Ollama模型
- `llama3.1:8b`
- `llama3.2:1b` 
- `qwen2.5:7b`
- `qwen2.5-coder:latest`
- 以及其他已安装的本地模型

#### OpenAI兼容API模型
- `qwen-plus`
- `qwen-turbo`
- `qwen-max`

### 3. 智能连接检查
- 点击"检查API连接"按钮时，系统会根据当前选择的API类型进行相应的连接测试
- Ollama: 检查本地11434端口的服务状态
- OpenAI: 验证API密钥和网络连接

### 4. 统一的查询处理
- 查询执行时会自动使用选择的API类型和对应的模型
- 处理信息中会显示当前使用的API类型

## 使用方法

### 步骤1: 选择API连接方式
1. 在"API连接方式"区域选择所需的连接类型
2. 系统会自动更新可用的模型列表

### 步骤2: 检查连接状态
1. 点击"🔍 检查API连接"按钮
2. 查看连接状态反馈信息

### 步骤3: 选择模型并执行查询
1. 从更新后的模型列表中选择合适的模型
2. 输入问题并配置其他参数
3. 点击"🚀 执行查询"

## 技术实现

### 核心函数

#### `update_models_by_api_type(api_type: str)`
根据API类型返回对应的模型列表

#### `check_connection_by_type(api_type: str)`
根据API类型执行相应的连接检查

#### `process_rag_query(..., api_type: str)`
处理查询时使用指定的API类型

### 事件绑定
```python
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

# 执行查询时传入API类型
rag_query_btn.click(
    fn=process_rag_query,
    inputs=[query_input, top_k_slider, model_dropdown, retrieval_enabled, multi_step_enabled, api_type_radio],
    outputs=[answer_output, processing_info, retrieved_docs, context_output, prompt_display]
)
```

## 配置要求

### Ollama配置
- 确保Ollama服务运行在localhost:11434
- 已安装所需的模型

### OpenAI兼容API配置
- 设置环境变量 `DASHSCOPE_API_KEY` 或 `OPENAI_API_KEY`
- 可选：设置 `OPENAI_BASE_URL`（默认使用通义千问API）

## 测试验证

运行测试脚本验证功能：
```bash
python test_rag_ui_modifications.py
```

测试内容包括：
1. ✅ API类型切换功能
2. ✅ 模型列表过滤
3. ✅ 连接状态检查
4. ✅ 服务初始化

## 用户体验改进

### 之前的问题
- 用户不清楚当前使用的是哪种API
- 模型列表混合显示，容易混淆
- 连接检查默认只检查Ollama

### 现在的优势
- 🎯 **明确的API选择**: 用户可以清楚地选择使用哪种API
- 📋 **分离的模型列表**: 根据API类型只显示相关模型
- 🔍 **智能连接检查**: 根据选择检查对应的API连接
- 🚀 **一致的用户体验**: 操作流程更加直观和统一

## 故障排除

### 常见问题

1. **Ollama连接失败**
   - 检查Ollama服务是否启动
   - 确认端口11434是否可访问

2. **OpenAI API连接失败**
   - 验证API密钥是否正确设置
   - 检查网络连接和防火墙设置

3. **模型列表为空**
   - Ollama: 确保已安装模型
   - OpenAI: 检查API权限和配额

## 总结

这次修改显著提升了RAG标签页的用户体验，使用户能够：
- 清楚地选择和切换API类型
- 看到对应的模型选项
- 获得准确的连接状态反馈
- 享受一致的操作体验

所有功能都经过了完整的测试验证，确保稳定可靠。