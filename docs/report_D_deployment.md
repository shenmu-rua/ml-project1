# 部署与工程化（D）

## 服务与配置

浏览器访问 Streamlit 前端，前端通过 FastAPI 请求分诊和单样本 SHAP。API 从 MLflow 加载已经注册的模型。容器环境里前端通过 `API_URL=http://api:8000` 访问后端，浏览器的 Swagger 链接由 `API_DOCS_URL` 指定。

| 配置 | 用途 |
| --- | --- |
| `API_URL` | Streamlit 访问 FastAPI 的地址 |
| `API_DOCS_URL` | 浏览器可访问的 Swagger UI 地址 |
| `MODEL_URI` | MLflow 模型 URI。联调可使用 `models:/road-severity-model/5` 固定版本 |
| `MLFLOW_TRACKING_URI` | API 访问模型注册库的地址 |
| `REQUEST_LOG_PATH` | API 请求日志路径，默认是 `logs/request_log.jsonl` |

Compose 默认启动 API、前端和 MLflow。`MODEL_URI` 为空时会使用 `dummy-v1`，供本地联调。现阶段 `/health` 只表明 API 能响应，正式环境还要用 `/model-info` 确认 `is_placeholder` 为 `false`、模型版本符合发布记录。完整请求目前会写入日志，生产日志的权限、轮转及保留期限由部署负责人核对。

## 本地验证

在项目环境的仓库根目录运行代码检查与测试。

```bash
ruff check app/ src/ tests/
python -m pytest tests/ -q
```

安装 Docker 后，可用 `docker compose up --build --detach --wait` 启动默认演示。CI 执行同类 Compose 冒烟，检查健康接口、预测和日志。真实模型的发布验收还需要用已有 MLflow 制品验证预测与 SHAP。

## 阿里云发布验收

公开网页为 [道路事故分诊](https://ml.shenmu.xyz/)，公开 API 文档为 [Swagger UI](https://ml.shenmu.xyz/api/docs)。以阿里云现有服务定义和反向代理配置为准，发布前核对服务名、工作目录、环境配置文件及上一个可用版本。Compose 用于本地与 CI 的联调。

1. 记录上一个可用的 Git 提交、模型版本 URI 和服务配置。若用生产别名，额外记录它实际指向的版本。
2. 用预发布或本地环境加载目标模型，确认页面、`/api/health` 和 `/api/model-info` 能响应。核对 `model_version`、`is_placeholder` 和两条分级界线。
3. 在网页载入项目示例，切换中英文，确认已填值保留。提交分诊后检查结果直接展示、SHAP 瀑布图出现，以及结果与模型信息使用相同版本。
4. 发布后用同一示例复核，记录提交、模型版本、分诊级别及验收时间。正式环境需另外核对反向代理的请求与并发限制，以及 MLflow 的访问范围。

## 回滚

1. 恢复到发布前记录的代码版本、服务配置和具体模型 URI。涉及多个服务时按部署记录恢复实际变更过的服务。
2. 用现有部署方式重新加载相关服务。`/api/model-info` 应显示上一可用模型，并与发布前记录的界线一致。
3. 重新走一遍网页示例、语言切换、分诊和 SHAP。记录回滚结果与异常现象，保留必要的请求 ID 供排查。
