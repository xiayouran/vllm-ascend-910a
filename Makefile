# vllm-ascend-910a 常用命令
IMAGE := vllm-ascend-910a:qwen38
COMPOSE := docker compose

.PHONY: build up down logs ps health shell client clean

## 构建镜像（自动下载定制基础镜像）
build:
	bash scripts/build.sh

## 构建（基础镜像已存在时）
build-fast:
	bash scripts/build.sh --skip-load

## 启动服务
up:
	$(COMPOSE) up -d

## 停止服务
down:
	$(COMPOSE) down

## 查看日志
logs:
	$(COMPOSE) logs -f

## 查看状态
ps:
	$(COMPOSE) ps

## 健康检查
health:
	curl -s -w "\nHTTP %{http_code}\n" http://localhost:8000/health

## 进入容器
shell:
	docker exec -it qwen38-910a bash

## 运行客户端示例（需先在服务器上跑）
client:
	python3 client/chat.py

## 清理（停止服务，保留镜像）
clean:
	$(COMPOSE) down
	@echo "镜像 ${IMAGE} 已保留，如需删除: docker rmi ${IMAGE}"
