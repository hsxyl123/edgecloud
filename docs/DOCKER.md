# Docker 打包与部署

Docker 部署包含 Mosquitto、云端 API、管理后端和 Streamlit 前端。Atlas 单独运行。

## 首次构建

先启动 Docker Desktop，等待状态显示 Engine running。在项目根目录执行：

```powershell
Copy-Item .env.example .env
notepad .env
docker compose --env-file .env -f docker/docker-compose.yml config
docker compose --env-file .env -f docker/docker-compose.yml build
docker compose --env-file .env -f docker/docker-compose.yml up -d
```

访问：

- 管理平台：http://localhost:8501
- 云端 Swagger：http://localhost:8000/docs
- 管理后端：http://localhost:9000

## 日常管理

```powershell
docker compose --env-file .env -f docker/docker-compose.yml ps
docker compose --env-file .env -f docker/docker-compose.yml logs -f
docker compose --env-file .env -f docker/docker-compose.yml restart
docker compose --env-file .env -f docker/docker-compose.yml down
```

只查看某个服务：

```powershell
docker compose --env-file .env -f docker/docker-compose.yml logs -f cloud-api
```

修改代码或依赖后重新构建：

```powershell
docker compose --env-file .env -f docker/docker-compose.yml up -d --build
```

## 打包到另一台电脑

方案一是复制整个项目，目标电脑安装 Docker Desktop 后执行首次构建命令。

方案二是导出镜像：

```powershell
docker save -o edge-cloud-images.tar edge-cloud-api:2.0 edge-cloud-platform:2.0 eclipse-mosquitto:2
```

目标电脑导入：

```powershell
docker load -i edge-cloud-images.tar
docker compose --env-file .env -f docker/docker-compose.yml up -d
```

仍需携带 `docker/docker-compose.yml`、`docker/mosquitto.conf` 和 `.env`。

## 数据备份

停止服务以获得一致备份：

```powershell
docker compose --env-file .env -f docker/docker-compose.yml stop
docker run --rm -v edge-cloud-system_cloud_data:/data -v ${PWD}:/backup alpine tar czf /backup/cloud_data.tar.gz -C /data .
docker run --rm -v edge-cloud-system_chroma_data:/data -v ${PWD}:/backup alpine tar czf /backup/chroma_data.tar.gz -C /data .
docker compose --env-file .env -f docker/docker-compose.yml start
```

恢复前先停止服务，再将压缩包解压回对应数据卷。

## 清理

普通停止不会删除数据卷。只有确认不再需要任务、上传文件和知识库时才执行：

```powershell
docker compose --env-file .env -f docker/docker-compose.yml down -v
```

该命令会永久删除 Compose 创建的数据卷。
