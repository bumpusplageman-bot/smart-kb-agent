# 🤖 Smart-KB-Agent：AI 驱动的智能知识库问答 Agent

<p align="center">
  <img src="docs/architecture.png" alt="Architecture" width="680">
</p>

<p align="center">
  <a href="#功能特性">功能特性</a> •
  <a href="#快速开始">快速开始</a> •
  <a href="#架构设计">架构设计</a> •
  <a href="#使用示例">使用示例</a> •
  <a href="#配置说明">配置说明</a> •
  <a href="#贡献指南">贡献指南</a>
</p>

---

## 项目简介

**Smart-KB-Agent** 是一个基于 RAG（Retrieval-Augmented Generation）架构的智能知识库问答系统。它支持多格式文档导入、语义检索和多轮对话，能够准确理解用户问题并从知识库中检索相关信息生成高质量回答。

本项目使用 **Claude Code** 作为核心开发工具，通过 AI 辅助编程实现端到端的 Agent 构建，展示了 AI 驱动开发的完整工作流。

### 核心痛点

- 企业内部知识分散在多个文档、Wiki、PDF 中，查找效率低
- 传统关键词搜索无法理解语义，召回率低
- 通用大模型缺乏企业私有知识，回答不准确

### 解决方案

通过 RAG + Agent 架构，将私有文档向量化存储，结合大语言模型的推理能力，实现精准的知识库问答。

---

## 功能特性

- **多格式文档支持**：PDF、Markdown、TXT、DOCX 等格式的文档导入与解析
- **智能文档分块**：基于语义的自适应文档切分，保留上下文完整性
- **向量语义检索**：使用 Embedding 模型将文档向量化，支持语义级别的精准检索
- **多轮对话记忆**：支持上下文感知的多轮对话，自动关联历史问答
- **Agent 工具调用**：集成搜索、计算、摘要等工具链，支持复杂任务的长链推理
- **多模型适配**：支持 Claude、MiMo、DeepSeek、GPT 等多个模型系列，可灵活切换
- **Web UI 界面**：内置 Gradio Web 界面，开箱即用
- **API 接口**：提供 RESTful API，方便集成到现有系统

---

## 架构设计

```
┌─────────────────────────────────────────────────┐
│                   Web UI / API                   │
├─────────────────────────────────────────────────┤
│                 Agent Orchestrator                │
│          (多轮对话 / 工具调用 / 意图识别)          │
├──────────┬──────────┬──────────┬────────────────┤
│  检索引擎  │  文档解析  │  记忆管理  │   工具链     │
│ (FAISS)  │ (Parser) │ (Memory) │  (Tools)      │
├──────────┴──────────┴──────────┴────────────────┤
│              Embedding / LLM 模型层               │
│     (Claude / MiMo / DeepSeek / OpenAI)          │
├─────────────────────────────────────────────────┤
│              向量数据库 (FAISS / Chroma)           │
└─────────────────────────────────────────────────┘
```

---

## 快速开始

### 环境要求

- Python >= 3.10
- pip 或 uv 包管理器

### 安装

```bash
# 克隆项目
git clone https://github.com/your-username/smart-kb-agent.git
cd smart-kb-agent

# 创建虚拟环境
python -m venv .venv
source .venv/bin/activate  # Linux/macOS
# .venv\Scripts\activate   # Windows

# 安装依赖
pip install -r requirements.txt
```

### 配置

```bash
# 复制配置模板
cp configs/config.example.yaml configs/config.yaml

# 编辑配置文件，填入你的 API Key
vim configs/config.yaml
```

### 运行

```bash
# 导入文档到知识库
python -m src.ingest --input ./docs/sample_data/

# 启动 Web UI
python -m src.app

# 或启动 API 服务
python -m src.api_server
```

访问 `http://localhost:7860` 打开 Web 界面。

---

## 使用示例

### Python SDK

```python
from src.agent import KBAgent

# 初始化 Agent
agent = KBAgent(config_path="configs/config.yaml")

# 导入文档
agent.ingest("./my_documents/")

# 提问
response = agent.chat("这个项目的技术架构是什么？")
print(response.answer)
print(response.sources)  # 引用来源
```

### API 调用

```bash
# 上传文档
curl -X POST http://localhost:8000/api/v1/documents \
  -F "file=@my_document.pdf"

# 提问
curl -X POST http://localhost:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"query": "项目的核心功能有哪些？", "session_id": "abc123"}'
```

### 命令行模式

```bash
python -m src.cli --kb ./knowledge_base/
# > 请输入你的问题：这份合同的关键条款是什么？
# Agent: 根据合同文档，关键条款包括...
```

---

## 配置说明

详见 `configs/config.example.yaml`，主要配置项：

| 配置项 | 说明 | 默认值 |
|--------|------|--------|
| `llm.provider` | LLM 服务商 (claude/mimo/deepseek/openai) | `claude` |
| `llm.model` | 模型名称 | `claude-sonnet-4-20250514` |
| `llm.api_key` | API Key | - |
| `embedding.model` | Embedding 模型 | `text-embedding-3-small` |
| `retriever.top_k` | 检索返回文档数 | `5` |
| `retriever.score_threshold` | 相似度阈值 | `0.7` |
| `chunking.chunk_size` | 文档分块大小 | `512` |
| `chunking.overlap` | 分块重叠大小 | `64` |
| `memory.max_turns` | 最大记忆轮数 | `10` |

---

## 项目结构

```
smart-kb-agent/
├── configs/
│   ├── config.example.yaml      # 配置模板
│   └── config.yaml              # 本地配置（不提交）
├── src/
│   ├── __init__.py
│   ├── agent.py                 # Agent 核心编排器
│   ├── app.py                   # Gradio Web UI
│   ├── api_server.py            # FastAPI 服务
│   ├── cli.py                   # 命令行交互
│   ├── ingest.py                # 文档导入入口
│   ├── document_parser.py       # 多格式文档解析
│   ├── chunker.py               # 智能文档分块
│   ├── embeddings.py            # Embedding 模型封装
│   ├── retriever.py             # 向量检索引擎
│   ├── memory.py                # 对话记忆管理
│   ├── llm_client.py            # 多模型 LLM 客户端
│   ├── tools.py                 # Agent 工具链
│   └── prompts.py               # Prompt 模板
├── tests/
│   ├── test_agent.py
│   ├── test_chunker.py
│   ├── test_retriever.py
│   └── test_parser.py
├── docs/
│   ├── architecture.png         # 架构图
│   └── sample_data/             # 示例文档
├── .gitignore
├── .env.example
├── LICENSE
├── README.md
└── requirements.txt
```

---

## 技术栈

| 组件 | 技术选型 |
|------|---------|
| LLM | Claude / MiMo / DeepSeek / GPT |
| Embedding | OpenAI / HuggingFace Sentence-Transformers |
| 向量数据库 | FAISS / ChromaDB |
| 文档解析 | PyMuPDF / python-docx / Unstructured |
| Web UI | Gradio |
| API | FastAPI + Uvicorn |
| 开发工具 | Claude Code |

---

## 贡献指南

欢迎贡献！请参考以下步骤：

1. Fork 本仓库
2. 创建功能分支：`git checkout -b feature/your-feature`
3. 提交更改：`git commit -m "feat: add your feature"`
4. 推送分支：`git push origin feature/your-feature`
5. 创建 Pull Request

请确保代码通过测试：

```bash
python -m pytest tests/ -v
```

---

## License

本项目采用 [MIT License](LICENSE) 开源。

---

## 致谢

- 本项目使用 [Claude Code](https://claude.ai) 作为核心 AI 开发工具
- 感谢 [Xiaomi MiMo](https://mimo.mi.com/) Orbit 百万亿 Token 计划的支持
