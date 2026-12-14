#!/bin/bash
# 通过统一入口 30001 验证推理、Function Call、思考分离、测速
BASE=http://127.0.0.1:30001/v1
OUT=/tmp/verify_results

cat > /tmp/p_basic.json <<'EOF'
{"model":"qwen3.8","messages":[{"role":"user","content":"用一句话解释什么是负载均衡。"}],"max_tokens":128}
EOF

cat > /tmp/p_fc.json <<'EOF'
{"model":"qwen3.8","messages":[{"role":"user","content":"北京天气怎么样?"}],"max_tokens":160,"tools":[{"type":"function","function":{"name":"get_weather","description":"查询天气","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]}
EOF

cat > /tmp/p_speed.json <<'EOF'
{"model":"qwen3.8","messages":[{"role":"user","content":"写一段关于秋天的短文,至少200字。"}],"max_tokens":256,"temperature":0.7}
EOF

echo "=== basic ===" > $OUT
curl -s -m 60 $BASE/chat/completions -H 'Content-Type: application/json' -d @/tmp/p_basic.json >> $OUT 2>&1
echo >> $OUT

echo "=== function_call ===" >> $OUT
curl -s -m 60 $BASE/chat/completions -H 'Content-Type: application/json' -d @/tmp/p_fc.json >> $OUT 2>&1
echo >> $OUT

echo "=== speed ===" >> $OUT
T0=$(date +%s%3N)
curl -s -m 120 $BASE/chat/completions -H 'Content-Type: application/json' -d @/tmp/p_speed.json > /tmp/p_speed_resp 2>&1
T1=$(date +%s%3N)
MS=$((T1-T0))
echo "elapsed_ms=$MS" >> $OUT
cat /tmp/p_speed_resp >> $OUT
echo >> $OUT

echo "=== lb_distribution (10x created) ===" >> $OUT
for i in $(seq 1 10); do
  curl -s -m 5 $BASE/models | grep -o '"created":[0-9]*' | head -1
done >> $OUT

echo DONE >> $OUT
