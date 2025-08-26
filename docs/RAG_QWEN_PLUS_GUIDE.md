# RAG服务qwen-plus支持指南

## 概述

RAG服务现已支持qwen-plus等在线模型，当本地ollama访问有问题时，可以无缝切换到在线API进行查询。

## 功能特性

### 🔄 智能API切换
- **本地模型**: `llama3.1:8b`, `llama3.2:1b`, `qwen2.5:7b`, `qwen2.5-coder:latest`
- **在线模型**: `qwen-plus`, `qwen-turbo`, `qwen-max`
- 根据用户选择的模型自动切换API类型

### 🌐 双API支持
- **Ollama API**: 本地部署的模型
- **OpenAI兼容API**: 阿里云DashScope等在线服务

### 🛡️ 降级机制
- 在线API初始化失败时自动降级到本地ollama
- 完善的错误处理和状态提示

## 环境配置

### 1. 安装依赖

```bash
pip install openai
```

### 2. 设置环境变量

#### 阿里云DashScope (推荐)
```bash
export DASHSCOPE_API_KEY="your_dashscope_api_key"
```

#### 通用OpenAI API
```bash
export OPENAI_API_KEY="your_api_key"
export OPENAI_BASE_URL="https://dashscope.aliyuncs.com/compatible-mode/v1"
```

### 3. 获取API密钥

1. 访问 [阿里云DashScope控制台](https://dashscope.console.aliyun.com/)
2. 创建API密钥
3. 设置环境变量

## 使用方法

### 1. 在RAG标签页中使用

1. 打开RAG标签页
2. 在"选择模型"下拉框中选择 `qwen-plus`
3. 输入问题并点击"🚀 执行查询"
4. 系统会自动使用在线API进行查询

### 2. 编程方式使用

```python
from src.search_engine.index_tab.index_service import IndexService
from src.search_engine.rag_tab.rag_service import RAGService

# 初始化索引服务
index_service = IndexService()

# 使用qwen-plus
rag_service = RAGService(
    index_service, 
    api_type="openai",
    default_model="qwen-plus"
)

# 执行查询
result = rag_service.rag_query(
    query="什么是人工智能？",
    top_k=5,
    model="qwen-plus",
    retrieval_enabled=True,
    multi_step=False
)

print(result["answer"])
```

## 模型对比

| 模型 | API类型 | 特点 | 适用场景 |
|------|---------|------|----------|
| llama3.1:8b | Ollama | 本地部署，隐私性好 | 离线环境，隐私要求高 |
| qwen-plus | OpenAI | 在线服务，性能强 | 网络环境好，追求性能 |
| qwen-turbo | OpenAI | 响应快速，成本低 | 快速响应需求 |
| qwen-max | OpenAI | 能力最强，成本高 | 复杂任务处理 |

## 状态检查

### 连接状态检查
点击"🔍 检查API连接"按钮可以检查当前API的连接状态：

- **Ollama**: 显示本地服务状态和可用模型
- **OpenAI API**: 显示在线服务连接状态和配置信息

### 系统状态
在"📊 系统状态"面板中可以查看：
- API类型
- 连接状态
- 可用模型列表
- 默认模型
- 索引统计信息

## 故障排除

### 1. OpenAI API连接失败

**问题**: `❌ OpenAI API连接失败`

**解决方案**:
1. 检查API密钥是否正确设置
2. 检查网络连接
3. 验证API密钥是否有效
4. 检查API配额是否充足

### 2. 环境变量未设置

**问题**: `使用 OpenAI API 需要设置 api_key`

**解决方案**:
```bash
# 设置环境变量
export DASHSCOPE_API_KEY="your_api_key"

# 或者在代码中直接传入
rag_service = RAGService(
    index_service,
    api_type="openai",
    api_key="your_api_key"
)
```

### 3. 模型不可用

**问题**: 选择的模型无法使用

**解决方案**:
1. 检查模型名称是否正确
2. 确认API密钥对应的服务支持该模型
3. 尝试使用其他可用模型

## 测试验证

运行测试脚本验证功能：

```bash
python test_rag_qwen_plus.py
```

测试内容包括：
- Ollama服务连接测试
- OpenAI API连接测试
- qwen-plus模型查询测试
- 性能和响应时间测试

## 最佳实践

### 1. 模型选择策略
- **开发测试**: 使用 `qwen-turbo` (快速响应)
- **生产环境**: 使用 `qwen-plus` (平衡性能和成本)
- **复杂任务**: 使用 `qwen-max` (最佳性能)

### 2. 错误处理
- 始终检查API连接状态
- 实现降级机制
- 记录详细的错误日志

### 3. 性能优化
- 合理设置 `top_k` 参数
- 根据任务复杂度选择合适的模型
- 监控API调用频率和成本

## 更新日志

### v1.0.0 (2025-08-26)
- ✅ 新增qwen-plus模型支持
- ✅ 实现智能API切换
- ✅ 添加OpenAI兼容接口
- ✅ 完善错误处理机制
- ✅ 更新UI界面支持

## 技术架构

```
RAG服务架构
├── RAGService (核心服务)
│   ├── API类型检测
│   ├── Ollama接口 (_call_ollama_api)
│   ├── OpenAI接口 (_call_openai_api)
│   └── 智能路由
├── 模型管理
│   ├── 本地模型列表
│   ├── 在线模型列表
│   └── 动态切换逻辑
└── UI界面
    ├── 模型选择器
    ├── 连接状态检查
    └── 查询处理
```

## 参考资料

- [阿里云DashScope文档](https://help.aliyun.com/zh/dashscope/)
- [OpenAI API文档](https://platform.openai.com/docs/api-reference)
- [Ollama文档](https://ollama.ai/docs)