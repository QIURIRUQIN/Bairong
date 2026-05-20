# 监管政策知识库（policies）

请将国内信贷监管相关政策、新规、通告、官方解读等文档放入本目录。
支持格式：`.md`、`.txt`、`.pdf`、`.docx`。

启动服务后，可通过两种方式入库：

1. 直接调用 API 上传：`POST /api/knowledge/upload`，并指定 `category=policies`
2. 在前端「知识库」页面上传

入库后会被自动分块并存入向量库（ChromaDB），归因分析时由 RAG Agent 自动检索。
