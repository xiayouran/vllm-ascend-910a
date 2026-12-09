#!/bin/bash
# 在 192.168.3.39 宿主机上重启 Qwen3.8-27B (910A) 服务
# 用法: bash restart_qwen38.sh
set -e
ssh -o BatchMode=yes liyanpeng@192.168.3.39 "docker exec qwen38-910a bash -c '
  echo \"[1/2] 清理旧 vllm 进程...\"
  for p in \$(ps -eo pid,stat,cmd | grep -iE \"vllm serve|VLLM::EngineCore|VLLM::Worker|resource_tracker\" | grep -v grep | grep -v \" Z \" | awk \"{print \\\$1}\"); do
    kill -9 \$p 2>/dev/null
  done
  sleep 5
  echo \"[2/2] 启动服务 (MTP 投机解码 + Function Call/qwen3_xml)...\"
'
docker exec -d qwen38-910a bash -c '/data/serve_spec.sh > /data/serve_spec.log 2>&1'
echo '已启动，日志: docker exec qwen38-910a tail -f /data/serve_spec.log'
"
echo "等待约 2 分钟后用 curl http://localhost:8000/health 验证"
