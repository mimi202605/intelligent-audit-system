# AutoAudit 智能审计决策系统 — Code Wiki

> **版本**: 1.0.0 | **更新日期**: 2026-06-11 | **语言**: Python 3.8+

---

## 目录

1. [项目概览](#1-项目概览)
2. [整体架构](#2-整体架构)
3. [目录结构](#3-目录结构)
4. [模块详解](#4-模块详解)
   - [4.1 启动入口 — `start.py`](#41-启动入口--startpy)
   - [4.2 系统配置 — `config.py`](#42-系统配置--configpy)
   - [4.3 Web 服务层 — `web/main.py`](#43-web-服务层--webmainpy)
   - [4.4 智能审计 Agent — `agents/audit_agent.py`](#44-智能审计-agent--agentsaudit_agentpy)
   - [4.5 知识图谱 — `knowledge_graph/`](#45-知识图谱--knowledge_graph)
   - [4.6 Agentic RAG — `rag/agentic_rag.py`](#46-agentic-rag--ragagentic_ragpy)
   - [4.7 训练管道 — `training/training_pipeline.py`](#47-训练管道--trainingtraining_pipelinepy)
   - [4.8 数据库初始化 — `database/init_db.py`](#48-数据库初始化--databaseinit_dbpy)
   - [4.9 前端模板 — `templates/`](#49-前端模板--templates)
5. [关键类与函数速查表](#5-关键类与函数速查表)
6. [API 接口文档](#6-api-接口文档)
7. [数据库设计](#7-数据库设计)
8. [知识图谱 Schema](#8-知识图谱-schema)
9. [依赖关系图](#9-依赖关系图)
10. [项目运行方式](#10-项目运行方式)
11. [配置项参考](#11-配置项参考)
12. [扩展与二次开发指南](#12-扩展与二次开发指南)

---

## 1. 项目概览

**AutoAudit** 是一个基于大语言模型（LLM）的智能审计平台，集成知识图谱、RAG（检索增强生成）、强化学习（RLHF）等前沿技术，为审计工作提供智能化支持。

### 核心能力

| 能力 | 说明 |
|---|---|
| 智能对话 Agent | 基于 LangChain 的多轮对话式审计决策 |
| 知识图谱 | 整合 COBIT、ISO27001、SOX、数据安全法、网络安全法等审计标准 |
| Agentic RAG | 智能检索增强生成，向量数据库 + 语义搜索 |
| 风险评估 | 自动识别和评估审计风险，输出风险等级评分 |
| 合规检查 | 对照审计标准进行合规性检查并生成整改建议 |
| 模型训练 | 支持 SFT、RLHF、LoRA 微调及 Benchmark 测评 |

### 技术栈总览

| 层次 | 技术 |
|---|---|
| **LLM 框架** | LangChain, LangGraph, Transformers, OpenAI SDK (通义千问) |
| **知识图谱** | Neo4j, NetworkX, spaCy, Stanza, jieba, pkuseg |
| **RAG 系统** | ChromaDB, FAISS, Sentence-Transformers |
| **模型训练** | PEFT (LoRA), TRL (PPO/RLHF), Accelerate, PyTorch |
| **Web 框架** | FastAPI, Uvicorn, Jinja2, Bootstrap 5 |
| **数据库** | MySQL (PyMySQL/SQLAlchemy), Neo4j |
| **数据处理** | Pandas, NumPy, scikit-learn, Matplotlib, Seaborn |

---

## 2. 整体架构

```
┌─────────────────────────────────────────────────────────────┐
│                     前端 (Browser)                           │
│   index.html / chat.html / audit.html / knowledge.html      │
│   training.html  (Jinja2 Templates + Bootstrap 5)            │
└──────────────────────────┬──────────────────────────────────┘
                           │ HTTP / REST API
┌──────────────────────────▼──────────────────────────────────┐
│                   Web 服务层 (FastAPI)                        │
│   web/main.py                                                │
│   - 路由分发 (/, /chat, /audit, /knowledge, /training)       │
│   - API 端点 (/api/chat, /api/audit, /api/knowledge/*, ...)  │
│   - 生命周期管理 & 依赖注入                                    │
└───────┬──────────────┬──────────────┬────────────────────────┘
        │              │              │
┌───────▼──────┐ ┌─────▼──────┐ ┌────▼─────────────┐
│ Audit Agent  │ │  RAG 系统   │ │ 知识图谱模块      │
│ (LangChain)  │ │ (agentic_rag)│ │ (builder + neo4j)│
│              │ │              │ │                   │
│ • 多轮对话   │ │ • 文档处理   │ │ • 实体抽取        │
│ • 风险评估   │ │ • 向量存储   │ │ • 关系抽取        │
│ • 合规检查   │ │ • 智能检索   │ │ • 图谱构建        │
│ • 会话管理   │ │ • 答案生成   │ │ • 图谱查询        │
└───────┬──────┘ └─────┬──────┘ └────┬─────────────┘
        │              │              │
┌───────▼──────────────▼──────────────▼────────────────────────┐
│                      数据层                                    │
│   MySQL (audit_system)          Neo4j (知识图谱图数据库)        │
│   - audit_items                 - Standard 节点               │
│   - audit_standards             - Process 节点                │
│   - audit_results               - Risk 节点                   │
│   - knowledge_entities/relations- Control 节点                │
│   - training_data               - 关系: COVERS/MITIGATES/...  │
│   - model_evaluations           ChromaDB + FAISS (向量索引)   │
│   - audit_conversations                                       │
└──────────────────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────────────────┐
│                     训练管道 (可选)                            │
│   DataCollector → SFTTrainer → RLHFTrainer → BenchmarkEval   │
└──────────────────────────────────────────────────────────────┘
```

### 数据流概要

1. **用户请求** → FastAPI 路由分发
2. **对话/审计** → `AuditAgent` 调用 LLM，结合 `AuditTools`（知识图谱查询、风险评估、合规检查）
3. **知识检索** → `RAGPipeline` 通过 `AgenticRetriever` 生成多查询变体，从 ChromaDB/FAISS 检索相关文档，再由 LLM 生成回答
4. **知识图谱** → `KnowledgeGraphBuilder` 从文本中抽取实体关系，存入 Neo4j 和 NetworkX 内存图
5. **模型训练** → `DataCollector` 收集训练数据 → `SFTTrainer` 微调 → `RLHFTrainer` RLHF 优化 → `BenchmarkEvaluator` 评估

---

## 3. 目录结构

```
/workspace/
├── agents/
│   └── audit_agent.py           # 智能审计 Agent（核心业务逻辑）
├── knowledge_graph/
│   ├── builder.py               # 知识图谱构建器（实体/关系抽取+Neo4j存储）
│   └── neo4j_init.py            # Neo4j 初始化（约束/索引/初始数据）
├── rag/
│   └── agentic_rag.py           # Agentic RAG 系统（文档处理+向量存储+检索+生成）
├── training/
│   └── training_pipeline.py     # 训练管道（SFT/RLHF/Benchmark）
├── web/
│   └── main.py                  # FastAPI Web 应用主入口
├── database/
│   └── init_db.py               # MySQL 数据库初始化脚本
├── templates/
│   ├── index.html               # 主页
│   ├── chat.html                # 智能对话页面
│   ├── audit.html               # 审计分析页面
│   ├── knowledge.html           # 知识管理页面
│   └── training.html            # 模型训练页面
├── config.py                    # 系统主配置文件
├── config.env                   # 环境变量配置
├── start.py                     # Python 启动脚本
├── start.sh                     # Linux/Mac 启动脚本
├── start.bat                    # Windows 启动脚本
├── requirements.txt             # Python 依赖清单
├── README.md                    # 项目说明文档
├── Project_Summary.md           # 项目总结文档
├── PyCharm_Setup_Guide.md       # PyCharm 配置指南
├── 下载模型说明.md               # 模型下载说明
└── LICENSE                      # MIT 许可证
```

---

## 4. 模块详解

### 4.1 启动入口 — `start.py`

**职责**: 系统启动前的前置检查和 Web 服务启动。

**关键函数**:

| 函数 | 说明 |
|---|---|
| `check_dependencies()` | 检查 `torch`, `transformers`, `langchain`, `neo4j` 等核心依赖是否可导入 |
| `check_directories()` | 从 `config.PATHS` 读取路径配置，创建 `data/`, `models/`, `logs/` 等必要目录 |
| `start_web_server()` | 使用 `uvicorn.run()` 启动 `web.main:app` |
| `main()` | 统一编排：检查依赖 → 检查目录 → 启动 Web 服务 |

**启动流程**:
```
main() → check_dependencies() → check_directories() → start_web_server()
```

---

### 4.2 系统配置 — `config.py`

**职责**: 集中管理所有系统配置，从环境变量 `config.env` 加载。

**配置项分组**:

```python
MYSQL_CONFIG       # MySQL 连接参数 (host, port, user, password, database)
NEO4J_CONFIG       # Neo4j 连接参数 (uri, user, password)
LLM_CONFIG         # LLM API 参数 (api_key, base_url, model, max_tokens, temperature)
PATHS              # 项目路径 (data, training_data, models, logs, static, templates)
WEB_CONFIG         # Web 服务配置 (host, port, debug)
AUDIT_CONFIG       # 审计配置 (max_audit_items, risk_threshold, 更新间隔)
TRAINING_CONFIG    # 训练超参数 (batch_size, learning_rate, num_epochs, ...)
```

**环境变量文件** (`config.env`):
```
MYSQL_HOST, MYSQL_PORT, MYSQL_USER, MYSQL_PASSWORD, MYSQL_DATABASE
NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD
QWEN_API_KEY, QWEN_BASE_URL
WEB_HOST, WEB_PORT, DEBUG
MAX_TOKENS, TEMPERATURE, TOP_P
```

---

### 4.3 Web 服务层 — `web/main.py`

**职责**: FastAPI Web 应用的主入口，定义路由、API 端点和生命周期管理。

**应用初始化和生命周期**:

```python
@asynccontextmanager
async def lifespan(app: FastAPI):
    # 启动: 创建目录结构
    yield
    # 关闭: 关闭 AuditAgent、KnowledgeGraphBuilder 连接
```

**全局依赖注入**:

| 函数 | 返回类型 | 说明 |
|---|---|---|
| `get_audit_agent()` | `AuditAgent` | 获取/创建审计 Agent 实例（单例） |
| `init_rag_lazy()` → `get_rag_pipeline()` | `RAGPipeline` | 延迟初始化 RAG（避免启动时下载模型） |
| `get_kg_builder()` | `KnowledgeGraphBuilder` | 获取/创建知识图谱构建器（单例） |
| `get_evaluator()` | `BenchmarkEvaluator` | 延迟初始化评估器 |

**路由表**:

| 路由 | 方法 | 模板 | 说明 |
|---|---|---|---|
| `/` | GET | `index.html` | 系统主页 |
| `/chat` | GET | `chat.html` | 智能对话页面 |
| `/audit` | GET | `audit.html` | 审计分析页面 |
| `/knowledge` | GET | `knowledge.html` | 知识管理页面 |
| `/training` | GET | `training.html` | 模型训练页面 |
| `/test` | GET | — | 健康检查（JSON） |

**API 端点**:

| 端点 | 方法 | 说明 |
|---|---|---|
| `/api/chat` | POST | 对话接口，接收 `ChatRequest` |
| `/api/audit` | POST | 审计分析接口，接收 `AuditRequest` |
| `/api/knowledge/add` | POST | 添加知识到 RAG 系统 |
| `/api/knowledge/query` | GET | 知识查询，参数 `question`, `context` |
| `/api/knowledge/build` | POST | 构建知识图谱，参数 `text`, `language` |
| `/api/knowledge/stats` | GET | 知识库统计信息 |
| `/api/training/evaluate` | POST | 模型评估接口 |
| `/api/session/history/{session_id}` | GET | 获取会话历史 |
| `/api/health` | GET | 系统健康检查 |

**请求模型** (Pydantic):

```python
class ChatRequest(BaseModel):
    message: str                      # 用户消息
    session_id: Optional[str] = None  # 会话ID（不传则自动生成）
    context: Optional[Dict] = None    # 上下文

class AuditRequest(BaseModel):
    audit_item: str                   # 审计项目名称
    audit_type: str                   # 审计类型
    standard_type: Optional[str] = None  # 参考标准
    risk_level: Optional[str] = None     # 风险等级

class KnowledgeRequest(BaseModel):
    text: str                         # 知识文本
    metadata: Optional[Dict] = None   # 元数据

class EvaluationRequest(BaseModel):
    model_path: str                   # 模型路径
    test_cases: Optional[List[Dict]] = None
```

---

### 4.4 智能审计 Agent — `agents/audit_agent.py`

**职责**: 基于 LangChain 的多轮对话引擎，集成知识图谱查询、风险评估、合规检查和整改建议生成。

#### 类: `AuditState` (TypedDict)

定义审计对话的状态结构：

| 字段 | 类型 | 说明 |
|---|---|---|
| `messages` | `List[BaseMessage]` | 对话消息列表 |
| `current_audit_item` | `Optional[Dict]` | 当前审计项目 |
| `audit_context` | `Dict` | 审计上下文 |
| `risk_assessment` | `Optional[Dict]` | 风险评估结果 |
| `compliance_check` | `Optional[Dict]` | 合规检查结果 |
| `recommendations` | `List[Dict]` | 整改建议列表 |
| `next_action` | `str` | 下一步动作 |
| `user_input` | `str` | 用户输入 |
| `session_id` | `str` | 会话ID |

#### 类: `AuditTools`

封装了与 Neo4j 和 MySQL 交互的审计工具方法：

| 方法 | 参数 | 返回 | 说明 |
|---|---|---|---|
| `query_knowledge_graph(query)` | 查询字符串 | JSON 字符串 | 从 Neo4j 模糊查询匹配的实体和关系 |
| `get_audit_standards(standard_type)` | 标准类型（可选） | JSON 字符串 | 从 MySQL `audit_standards` 表查询审计标准 |
| `assess_risk(audit_item, context)` | 审计项目、上下文 | JSON 字符串 | 从知识图谱匹配风险节点并计算风险评分 |
| `check_compliance(audit_item, standard_type)` | 审计项目、标准类型 | JSON 字符串 | 检查流程是否被指定标准覆盖并计算合规评分 |
| `generate_recommendations(audit_item, risk, compliance)` | 审计项目、风险、合规结果 | JSON 字符串 | 根据风险等级和合规评分生成分级整改建议 |

**风险评估算法**:
```
风险评分 = Σ(风险因子[风险节点.level]) / 风险节点数量
风险因子: 高=0.9, 中=0.6, 低=0.3
默认风险评分: 0.5
```

**合规评分算法**:
```
合规评分 = min(符合项数量 × 20, 100)
```

#### 类: `AuditAgent`

核心对话引擎：

| 方法 | 说明 |
|---|---|
| `__init__()` | 初始化 LLM (ChatOpenAI via 通义千问)、AuditTools、会话内存、5个 LangChain Tool、系统提示模板 |
| `process_audit_query(user_input, session_id)` | 处理单次审计查询：维护会话历史 → 调用 LLM → 解析审计信息 |
| `_parse_audit_response(response)` | 从 LLM 响应中提取 JSON 格式的审计信息 |
| `get_session_history(session_id)` | 获取指定会话的历史消息 |
| `close()` | 关闭 Neo4j 和 MySQL 连接 |

**LLM 配置**: 使用通义千问 (Qwen) 模型，通过兼容 OpenAI 的 API 调用。

---

### 4.5 知识图谱 — `knowledge_graph/`

#### 4.5.1 `builder.py` — KnowledgeGraphBuilder

**职责**: 从文本中自动构建审计领域知识图谱。

##### 类: `EntityExtractor`

| 方法 | 说明 |
|---|---|
| `extract_entities_en(text)` | 使用 **spaCy** (`en_core_web_sm`) 进行英文实体识别 |
| `extract_entities_zh(text)` | 使用 **Stanza** 进行中文实体识别 |
| `extract_custom_entities(text)` | 基于正则表达式的审计领域特定实体识别，覆盖 5 类实体模式 |
| `extract_entities(text, language)` | 综合入口：自动检测语言 → 通用 NER + 自定义实体 → 去重 |

**自定义实体类型**:
- `AUDIT_STANDARD`: COBIT, ISO 27001, SOX, GDPR, 数据安全法等
- `RISK_TYPE`: 数据泄露, 系统故障, 合规风险等
- `CONTROL_TYPE`: 访问控制, 数据加密, 审计日志等
- `PROCESS_TYPE`: 用户管理, 财务报告, 数据备份等
- `SYSTEM_TYPE`: ERP系统, CRM系统, 财务系统等

##### 类: `RelationExtractor`

| 方法 | 说明 |
|---|---|
| `extract_relations(text, entities)` | 基于正则模式匹配抽取实体间关系 |

**支持的关系类型**: `COVERS`（覆盖）, `MITIGATES`（缓解）, `ADDRESSES`（应对）, `IMPLEMENTS`（实施）, `RELATED_TO`（关联）

##### 类: `KnowledgeGraphBuilder`

| 方法 | 说明 |
|---|---|
| `build_from_text(text, language)` | 从单段文本构建知识图谱 |
| `build_from_documents(documents, language)` | 从多文档构建并合并实体 |
| `_build_networkx_graph(entities, relations)` | 构建 NetworkX 有向图（内存） |
| `_store_to_neo4j(entities, relations)` | 将实体/关系写入 Neo4j |
| `_merge_entities(entities)` | 合并重复实体（大小写不敏感） |
| `query_graph(query)` | Cypher 查询 Neo4j 图 |
| `get_graph_statistics()` | 获取节点和关系统计 |

#### 4.5.2 `neo4j_init.py` — Neo4jManager

**职责**: 初始化 Neo4j 图数据库 Schema 和初始审计领域数据。

##### 类: `Neo4jManager`

| 方法 | 说明 |
|---|---|
| `create_constraints()` | 为 `Entity`, `Standard`, `Process`, `Risk`, `Control` 创建唯一性约束 |
| `create_indexes()` | 为常用属性（name, type, level）创建 B-tree 索引 |
| `create_initial_nodes()` | 创建初始节点：5 个审计标准、5 个业务流程、5 个风险、5 个控制措施 |
| `create_initial_relationships()` | 创建初始关系：标准覆盖流程、流程缓解风险、控制应对风险、控制实施流程 |
| `initialize_knowledge_graph()` | 统一编排上述四步 |

**初始数据量**: 20 个节点, 30 条关系。

---

### 4.6 Agentic RAG — `rag/agentic_rag.py`

**职责**: 完整的检索增强生成管道，支持文档处理、向量存储、智能检索和答案生成。

#### 类: `DocumentProcessor`

| 方法 | 说明 |
|---|---|
| `process_text(text, metadata)` | 使用 `RecursiveCharacterTextSplitter` 将文本分割为 1000 字符块（200 字符重叠） |
| `process_file(file_path)` | 读取文件内容并处理 |
| `process_web_content(url)` | 爬取网页内容（requests + BeautifulSoup）并处理 |

#### 类: `VectorStoreManager`

| 方法 | 说明 |
|---|---|
| `add_documents(documents)` | 同时写入 ChromaDB（持久化）和 FAISS（内存内积索引） |
| `similarity_search(query, k)` | 双路检索：ChromaDB + FAISS，合并去重后返回 top-k |
| `get_collection_stats()` | 获取集合的文档总数和索引大小 |

**嵌入模型**: `paraphrase-multilingual-MiniLM-L12-v2`（优先使用本地模型，其次从 HuggingFace 镜像下载）

#### 类: `AgenticRetriever`

| 方法 | 说明 |
|---|---|
| `generate_queries(original_query)` | 使用 LLM 生成 3 个查询变体（同义/相关表达） |
| `retrieve_documents(query, k)` | 对原始查询 + 变体查询分别检索，合并去重排序 |
| `contextual_retrieval(query, context, k)` | 将审计类型、标准类型、风险等级拼接到查询中进行上下文感知检索 |

#### 类: `RAGPipeline`

顶层封装，组合上述三个组件：

| 方法 | 说明 |
|---|---|
| `add_knowledge(text, metadata)` | 添加知识文本 |
| `add_file(file_path)` | 添加文件 |
| `add_web_content(url)` | 添加网页内容 |
| `query(question, context, k)` | 完整 RAG 查询：检索 → 构建上下文 → LLM 生成回答 → 计算置信度 |
| `_calculate_confidence(documents, question)` | 置信度 = FAISS 平均分 × 0.7 + 文档数量因子 × 0.3 |
| `get_statistics()` | 系统统计信息 |

---

### 4.7 训练管道 — `training/training_pipeline.py`

**职责**: 审计领域模型的训练和评估。

#### 数据类: `TrainingData`

```python
@dataclass
class TrainingData:
    instruction: str   # 指令
    input: str         # 输入（可为空）
    output: str        # 期望输出
    category: str      # 类别
    difficulty: str    # 难度
    source: str        # 来源
```

#### 类: `DataCollector`

| 方法 | 说明 |
|---|---|
| `collect_audit_standards_data()` | 收集 COBIT、ISO27001、SOX、数据安全法相关 QA 对 |
| `collect_risk_assessment_data()` | 收集风险评估场景 QA 对 |
| `collect_compliance_check_data()` | 收集合规检查场景 QA 对 |
| `collect_web_data()` | 从 ISACA/ISO/SEC 官网爬取数据 |
| `collect_all_data()` | 汇总所有数据源 |
| `save_data(data, file_path)` | 保存为 JSON |

#### 类: `SFTTrainer`

| 方法 | 说明 |
|---|---|
| `setup_model()` | 加载预训练模型 `Qwen/Qwen-7B-Chat` |
| `prepare_dataset(data)` | 格式化为 `ChatML` 格式并划分训练/测试集（9:1） |
| `train(train_dataset, eval_dataset)` | 使用 HF Trainer 进行监督微调，支持早停 |

#### 类: `RLHFTrainer`

| 方法 | 说明 |
|---|---|
| `setup_reward_model()` | 加载 `OpenAssistant/reward-model-deberta-v3-large-v2` |
| `train_reward_model(preference_data)` | 训练奖励模型（`RewardTrainer`） |
| `train_with_ppo(dataset)` | 使用 PPOTrainer 进行 PPO 强化学习训练 |
| `_calculate_reward(query, response)` | 基于长度（30%）和审计关键词（70%）计算奖励分数 |

#### 类: `BenchmarkEvaluator`

| 方法 | 说明 |
|---|---|
| `create_test_cases()` | 创建 5 个预定义测试用例（治理/风险/合规/安全/数据保护） |
| `evaluate_model(model, tokenizer, test_cases)` | 完整评估流程：生成 → 评估 → 汇总 |
| `_evaluate_response(...)` | 多维度评分（准确性/完整性/专业性/实用性/合规性） |
| `_calculate_overall_metrics(results)` | 汇总总分和类别分 |

---

### 4.8 数据库初始化 — `database/init_db.py`

**职责**: 创建 MySQL 数据库和全部业务表，插入初始种子数据。

#### 表结构

| 表名 | 用途 | 核心字段 |
|---|---|---|
| `audit_items` | 审计项目 | item_name, item_type(ENUM), risk_level(ENUM), status(ENUM) |
| `audit_standards` | 审计标准 | standard_name, standard_type(ENUM), version, requirements(JSON) |
| `audit_results` | 审计结果 | compliance_score, risk_score, findings, recommendations |
| `knowledge_entities` | 知识图谱实体 | entity_id(UNIQUE), entity_type(ENUM), properties(JSON) |
| `knowledge_relations` | 知识图谱关系 | source/target_entity_id(FK), relation_type, confidence |
| `training_data` | 训练数据 | data_type(ENUM), input_text, output_text, label_score |
| `model_evaluations` | 模型评估 | model_name, evaluation_type(ENUM), metrics(JSON) |
| `audit_conversations` | 对话记录 | session_id(INDEX), user_input, agent_response, context(JSON) |

**初始数据**:
- 5 条审计标准（COBIT 2019、ISO 27001:2022、SOX、数据安全法、网络安全法）
- 5 条审计项目（ERP 系统安全审计、财务流程合规、数据保护合规等）

---

### 4.9 前端模板 — `templates/`

5 个 HTML 页面，使用 **Bootstrap 5** + **Font Awesome 6** + 原生 JavaScript：

| 页面 | 核心交互 |
|---|---|
| `index.html` | 展示功能卡片、统计数据（AJAX 加载）、技术架构 |
| `chat.html` | 对话界面：消息发送/显示、打字指示器、审计上下文/风险评估面板、会话ID 管理、快速操作按钮 |
| `audit.html` | 审计配置表单 → 提交到 `/api/audit` → 展示结果（审计结论/风险评估/合规检查/整改建议） |
| `knowledge.html` | 知识添加表单、文件上传、知识搜索（调用 RAG API）、知识图谱入口 |
| `training.html` | 训练类型选择、模拟进度条、评估触发、训练历史表格 |

---

## 5. 关键类与函数速查表

### 5.1 核心流程入口

| 入口 | 文件:行号 | 说明 |
|---|---|---|
| `main()` | `start.py:95` | 系统启动主函数 |
| `lifespan()` | `web/main.py:34` | FastAPI 生命周期管理 |
| `AuditAgent.__init__()` | `agents/audit_agent.py:268` | Agent 初始化 |
| `RAGPipeline.__init__()` | `rag/agentic_rag.py:348` | RAG 管道初始化 |
| `KnowledgeGraphBuilder.__init__()` | `knowledge_graph/builder.py:233` | 图谱构建器初始化 |
| `Neo4jManager.initialize_knowledge_graph()` | `knowledge_graph/neo4j_init.py:381` | Neo4j 初始化 |

### 5.2 关键 API 处理函数

| 函数 | 文件:行号 | 说明 |
|---|---|---|
| `chat_api()` | `web/main.py:179` | `/api/chat` 处理器 |
| `audit_api()` | `web/main.py:208` | `/api/audit` 处理器 |
| `add_knowledge_api()` | `web/main.py:238` | `/api/knowledge/add` 处理器 |
| `query_knowledge_api()` | `web/main.py:257` | `/api/knowledge/query` 处理器 |
| `build_knowledge_graph_api()` | `web/main.py:283` | `/api/knowledge/build` 处理器 |
| `evaluate_model_api()` | `web/main.py:325` | `/api/training/evaluate` 处理器 |

### 5.3 核心业务方法

| 方法 | 文件:行号 | 说明 |
|---|---|---|
| `AuditAgent.process_audit_query()` | `agents/audit_agent.py:324` | 对话处理（单次） |
| `AuditTools.assess_risk()` | `agents/audit_agent.py:118` | 风险评估 |
| `AuditTools.check_compliance()` | `agents/audit_agent.py:171` | 合规检查 |
| `AuditTools.query_knowledge_graph()` | `agents/audit_agent.py:47` | 图谱查询 |
| `AuditTools.generate_recommendations()` | `agents/audit_agent.py:215` | 生成整改建议 |
| `EntityExtractor.extract_entities()` | `knowledge_graph/builder.py:133` | 综合实体抽取 |
| `RelationExtractor.extract_relations()` | `knowledge_graph/builder.py:197` | 关系抽取 |
| `KnowledgeGraphBuilder.build_from_text()` | `knowledge_graph/builder.py:245` | 从文本构建图谱 |
| `DocumentProcessor.process_text()` | `rag/agentic_rag.py:50` | 文档切分 |
| `VectorStoreManager.similarity_search()` | `rag/agentic_rag.py:193` | 向量相似搜索 |
| `AgenticRetriever.retrieve_documents()` | `rag/agentic_rag.py:291` | 多查询检索 |
| `RAGPipeline.query()` | `rag/agentic_rag.py:412` | RAG 查询 |
| `SFTTrainer.train()` | `training/training_pipeline.py:326` | SFT 训练 |
| `RLHFTrainer.train_with_ppo()` | `training/training_pipeline.py:450` | PPO 训练 |
| `BenchmarkEvaluator.evaluate_model()` | `training/training_pipeline.py:574` | 模型评估 |

---

## 6. API 接口文档

### POST `/api/chat`

```json
// 请求
{
    "message": "请对ERP系统进行安全审计",
    "session_id": "optional_session_id",
    "context": {}
}
// 响应
{
    "success": true,
    "session_id": "session_20240611_120000",
    "response": "基于COBIT 2019标准，对ERP系统进行安全审计...",
    "audit_context": {},
    "risk_assessment": null,
    "compliance_check": null,
    "recommendations": [],
    "timestamp": "2026-06-11T12:00:00"
}
```

### POST `/api/audit`

```json
// 请求
{
    "audit_item": "ERP系统",
    "audit_type": "安全审计",
    "standard_type": "COBIT",
    "risk_level": "高"
}
// 响应
{
    "success": true,
    "audit_item": "ERP系统",
    "audit_type": "安全审计",
    "result": { "response": "...", "audit_context": {}, ... },
    "timestamp": "2026-06-11T12:00:00"
}
```

### POST `/api/knowledge/add`

```json
// 请求
{
    "text": "COBIT 2019是ISACA发布的IT治理和管理框架...",
    "metadata": { "source": "COBIT标准文档", "type": "standard" }
}
// 响应
{ "success": true, "message": "知识添加成功", "timestamp": "..." }
```

### GET `/api/knowledge/query?question=xxx&context={"audit_type":"安全审计"}`

```json
// 响应
{
    "success": true,
    "question": "...",
    "result": {
        "answer": "基于上下文信息...",
        "sources": [{ "source": "...", "content": "...", "score": 0.85 }],
        "confidence": 0.92,
        "retrieved_docs_count": 3
    },
    "timestamp": "..."
}
```

### POST `/api/knowledge/build`

```
// 请求 (Form Data)
text=COBIT 2019框架为IT治理提供指导...
language=auto
```

### GET `/api/health`

```json
{ "status": "healthy", "timestamp": "...", "version": "1.0.0" }
```

### GET `/api/session/history/{session_id}`

```json
{
    "success": true,
    "session_id": "...",
    "history": [
        { "type": "human", "content": "...", "timestamp": "..." },
        { "type": "ai", "content": "...", "timestamp": "..." }
    ]
}
```

---

## 7. 数据库设计

### MySQL — `audit_system`

```
audit_items ──────┐
  id (PK)          │
  item_name        │ 1:N
  item_type        │
  risk_level       │
  status           │
                   ▼
audit_results ─────┤
  id (PK)          │
  audit_item_id(FK)┤
  standard_id (FK)─┼── audit_standards
  compliance_score │     id (PK)
  risk_score       │     standard_name
  findings         │     standard_type
  recommendations  │     version
                   │     requirements (JSON)
knowledge_entities ─┐
  entity_id (UNIQUE) │
  entity_name        │ 1:N (source) / 1:N (target)
  entity_type        │
                     ▼
knowledge_relations ─┤
  source_entity_id(FK)
  target_entity_id(FK)
  relation_type
  confidence

training_data
  id (PK), data_type, input_text, output_text, label_score

model_evaluations
  id (PK), model_name, evaluation_type, metrics (JSON)

audit_conversations
  id (PK), session_id, user_input, agent_response, context (JSON)
```

### ER 关系

```
audit_items ──< audit_results >── audit_standards
knowledge_entities ──< knowledge_relations >── knowledge_entities
```

---

## 8. 知识图谱 Schema

### Neo4j 节点类型

| Label | 属性 | 初始数量 |
|---|---|---|
| `Standard` | id, name, type, version, description, domains/controls/... | 5 |
| `Process` | id, name, description, risk_level, category | 5 |
| `Risk` | id, name, description, level, category | 5 |
| `Control` | id, name, description, type, effectiveness | 5 |
| `Entity` | text, label, confidence | 动态 |

### 关系类型

| 关系 | 方向 | 含义 | 属性 |
|---|---|---|---|
| `COVERS` | Standard → Process | 标准覆盖流程 | coverage |
| `MITIGATES` | Process → Risk | 流程缓解风险 | mitigation_level |
| `ADDRESSES` | Control → Risk | 控制应对风险 | effectiveness |
| `IMPLEMENTS` | Control → Process | 控制实施于流程 | implementation_level |
| `RELATES_TO` | Entity → Entity | 动态实体关联 | type, confidence, context |

### 图谱示例（子图）

```
(COBIT 2019)-[:COVERS {coverage:0.8}]→(用户权限管理)
(用户权限管理)-[:MITIGATES {mitigation_level:0.8}]→(数据泄露风险)
(访问控制)-[:ADDRESSES {effectiveness:0.9}]→(数据泄露风险)
(访问控制)-[:IMPLEMENTS {implementation_level:0.9}]→(用户权限管理)
```

---

## 9. 依赖关系图

### 模块间依赖

```
web/main.py
  ├── agents/audit_agent.py
  │     ├── config.py (LLM_CONFIG, NEO4J_CONFIG, MYSQL_CONFIG)
  │     ├── langchain_openai, langchain_core
  │     ├── pymysql (MySQL)
  │     └── neo4j (Neo4j)
  ├── knowledge_graph/builder.py
  │     ├── config.py (NEO4J_CONFIG, PATHS)
  │     ├── spacy, stanza, jieba, pkuseg
  │     ├── networkx
  │     └── neo4j
  ├── rag/agentic_rag.py
  │     ├── config.py (PATHS, LLM_CONFIG)
  │     ├── sentence_transformers, faiss, chromadb
  │     ├── langchain_core, langchain_community, langchain_openai
  │     ├── langchain_text_splitters
  │     └── requests, beautifulsoup4
  └── training/training_pipeline.py
        ├── config.py (PATHS, LLM_CONFIG, TRAINING_CONFIG)
        ├── transformers, datasets, peft, trl, accelerate
        ├── torch, sklearn, wandb
        └── requests, beautifulsoup4

start.py
  ├── config.py
  └── web/main.py
```

### 外部依赖拓扑

```
应用层: FastAPI, Uvicorn, Jinja2, pydantic
   ↓
AI 层: langchain, langgraph, langchain-openai, langchain-community
       transformers, sentence-transformers, torch
   ↓
数据层: neo4j, pymysql, sqlalchemy, chromadb, faiss-cpu
   ↓
NLP 层: spacy, stanza, jieba, pkuseg
   ↓
训练层: peft, trl, accelerate, datasets, scikit-learn
   ↓
工具层: pandas, numpy, matplotlib, seaborn, tqdm, loguru
```

---

## 10. 项目运行方式

### 环境要求

- Python 3.8+
- MySQL 8.0+
- Neo4j 5.0+
- 8GB+ RAM

### 方式一：一键启动

**Linux/Mac**:
```bash
chmod +x start.sh
./start.sh
```

**Windows**:
```cmd
start.bat
```

### 方式二：手动启动

```bash
# 1. 创建虚拟环境
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 2. 安装依赖
pip install -r requirements.txt

# 3. 安装 spaCy 模型
python -m spacy download en_core_web_sm

# 4. 配置环境变量
cp config.env config.env  # 已有，直接编辑
# 编辑 config.env: 填入 MySQL/Neo4j 连接信息、通义千问 API Key

# 5. 初始化数据库
python database/init_db.py       # MySQL
python knowledge_graph/neo4j_init.py  # Neo4j

# 6. 启动服务
python web/main.py
# 或
python start.py
```

### 访问地址

- 主页: `http://localhost:8000`
- 对话: `http://localhost:8000/chat`
- 审计分析: `http://localhost:8000/audit`
- 知识管理: `http://localhost:8000/knowledge`
- 模型训练: `http://localhost:8000/training`
- 健康检查: `http://localhost:8000/api/health`

### 模型下载注意事项

如需使用 RAG 功能，Sentece-Transformers 模型下载可能失败：

```bash
# 使用 HF 镜像站
export HF_ENDPOINT=https://hf-mirror.com
# 或手动下载 paraphrase-multilingual-MiniLM-L12-v2 到 ./models/ 目录
```

---

## 11. 配置项参考

### `config.env` 完整示例

```env
# MySQL
MYSQL_HOST=localhost
MYSQL_PORT=3306
MYSQL_USER=root
MYSQL_PASSWORD=your_password
MYSQL_DATABASE=audit_system

# Neo4j
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=your_password

# LLM (通义千问)
QWEN_API_KEY=sk-your-api-key
QWEN_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1

# Web
WEB_HOST=0.0.0.0
WEB_PORT=8000
DEBUG=True

# LLM 参数
MAX_TOKENS=4096
TEMPERATURE=0.7
TOP_P=0.9
```

### `config.py` 关键默认值

| 配置项 | 默认值 | 说明 |
|---|---|---|
| `LLM_CONFIG.model` | `qwen-turbo` | 使用的 LLM 模型 |
| `LLM_CONFIG.max_tokens` | `4096` | 最大输出 Token 数 |
| `LLM_CONFIG.temperature` | `0.7` | 生成温度 |
| `TRAINING_CONFIG.batch_size` | `8` | 训练批次大小 |
| `TRAINING_CONFIG.learning_rate` | `2e-5` | 学习率 |
| `TRAINING_CONFIG.num_epochs` | `3` | 训练轮数 |
| `AUDIT_CONFIG.risk_threshold` | `0.7` | 高风险阈值 |
| `AUDIT_CONFIG.max_audit_items` | `1000` | 最大审计项目数 |

---

## 12. 扩展与二次开发指南

### 添加新的审计标准

1. 在 `database/init_db.py` 的 `insert_initial_data()` 中添加标准记录（MySQL）
2. 在 `knowledge_graph/neo4j_init.py` 的 `create_initial_nodes()` 中添加 Standard 节点（Neo4j）
3. 在 `knowledge_graph/builder.py` 的 `EntityExtractor.extract_custom_entities()` 中添加实体识别正则
4. 在 `training/training_pipeline.py` 的 `DataCollector` 中添加训练数据

### 添加新的 LLM 提供商

1. 修改 `config.py` 中的 `LLM_CONFIG` 添加新的 API 参数
2. 在 `config.env` 中添加对应的环境变量
3. 在 `agents/audit_agent.py` 中修改 `ChatOpenAI` 的初始化参数（`base_url`, `api_key`）

### 扩展 RAG 功能

- 添加新的文档格式支持：在 `DocumentProcessor` 中添加新的 `process_*` 方法
- 替换嵌入模型：修改 `VectorStoreManager.__init__()` 中的 `model_name`
- 增强检索策略：修改 `AgenticRetriever.generate_queries()` 的 Prompt

### 添加新的前端页面

1. 在 `templates/` 中创建 HTML 文件（继承 Bootstrap 5 模板风格）
2. 在 `web/main.py` 中添加路由：
   ```python
   @app.get("/new_page", response_class=HTMLResponse)
   async def new_page(request: Request):
       return templates.TemplateResponse("new_page.html", {"request": request})
   ```

### 单元测试建议

目前项目未包含自动化测试。建议添加：

```
tests/
├── test_audit_agent.py       # 测试 AuditAgent 对话逻辑
├── test_knowledge_graph.py   # 测试实体/关系抽取
├── test_rag.py               # 测试 RAG 检索和生成
├── test_training.py          # 测试训练管道
└── test_web_api.py           # 使用 TestClient 测试 API
```

---

*本文档由代码自动分析生成，记录了 AutoAudit 智能审计决策系统的完整架构、核心模块、API 接口和运行方式。*