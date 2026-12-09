#!/bin/bash
set -e
echo "=== 1. 备份原脚本 ==="
docker exec qwen38-910a bash -c 'cp -n /data/serve_spec.sh /data/serve_spec.sh.bak_fc 2>/dev/null || true; echo backup_ok'

echo "=== 2. 注入 function call 参数 ==="
docker exec qwen38-910a python3 -c '
p="/data/serve_spec.sh"
s=open(p).read()
if "--enable-auto-tool-choice" not in s:
    anchor="  --no-enable-prefix-caching \\\n"
    add=anchor+"  --enable-auto-tool-choice \\\n  --tool-call-parser qwen3_xml \\\n"
    if anchor not in s:
        # 兼容: 找 speculative-config 行末尾插入
        lines=s.splitlines()
        out=[]
        for ln in lines:
            out.append(ln)
            if "speculative-config" in ln:
                out[-1]=ln.rstrip()
                out.append("  --enable-auto-tool-choice \\")
                out.append("  --tool-call-parser qwen3_xml \\")
        s="\n".join(out)+"\n"
    else:
        s=s.replace(anchor, add, 1)
open(p,"w").write(s)
print("patched")
'
echo "=== 3. 校验脚本 ==="
docker exec qwen38-910a tail -16 /data/serve_spec.sh
docker exec qwen38-910a bash -n /data/serve_spec.sh && echo SYNTAX_OK

echo "=== 4. 清理旧进程 ==="
docker exec qwen38-910a bash -c 'for p in $(ps -eo pid,stat,cmd | grep -iE "vllm serve|VLLM::EngineCore|VLLM::Worker|resource_tracker" | grep -v grep | grep -v " Z " | awk "{print \$1}"); do kill -9 $p 2>/dev/null; done; sleep 5; echo REMAIN=$(ps -eo pid,stat,cmd | grep -iE "vllm serve|VLLM::EngineCore|VLLM::Worker|resource_tracker" | grep -v grep | grep -v " Z " | wc -l)'

echo "=== 5. 启动 ==="
docker exec -d qwen38-910a bash -c 'rm -f /data/serve_spec.log; /data/serve_spec.sh > /data/serve_spec.log 2>&1'
echo LAUNCHED
