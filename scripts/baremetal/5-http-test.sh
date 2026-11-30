#!/bin/sh
# 5-http-test.sh -- the requests against the instance, and the chat answer
# compared with what the Linux binary gave for the same model, prompt and
# length on the helper (out/expected.txt, byte for byte after the JSON is
# decoded). Exit status 0 only if everything matches.
. "$(dirname "$0")/config.sh"
need ip 3-launch.sh
URL="http://$(get ip):$HTTP_PORT"
AUTH="Authorization: Bearer $(get token)"
fail=0

code=$(curl -sS -m 20 -o "$OUT/healthz.txt" -w '%{http_code}' "$URL/healthz" || echo 000)
if [ "$code" = 200 ] && [ "$(cat "$OUT/healthz.txt")" = ok ]; then echo "ok   /healthz"
else echo "FAIL /healthz ($code)"; fail=1; fi

code=$(curl -sS -m 20 -o "$OUT/models-noauth.json" -w '%{http_code}' "$URL/v1/models" || echo 000)
if [ "$code" = 401 ]; then echo "ok   /v1/models without the token -> 401"
else echo "FAIL /v1/models without the token ($code)"; fail=1; fi

code=$(curl -sS -m 20 -H "$AUTH" -o "$OUT/models.json" -w '%{http_code}' "$URL/v1/models" || echo 000)
if [ "$code" = 200 ] && grep -q "\"id\":\"$MODEL_NAME\"" "$OUT/models.json"; then echo "ok   /v1/models"
else echo "FAIL /v1/models ($code)"; fail=1; fi

BODY=$(PROMPT="$PROMPT" MAX_TOKENS="$MAX_TOKENS" python3 -c '
import json, os
print(json.dumps({"messages": [{"role": "user", "content": os.environ["PROMPT"]}],
                  "max_tokens": int(os.environ["MAX_TOKENS"])}))')
t0=$(date +%s)
code=$(curl -sS -m 600 -H "$AUTH" -H 'Content-Type: application/json' -d "$BODY" \
       -o "$OUT/chat.json" -w '%{http_code}' "$URL/v1/chat/completions" || echo 000)
t1=$(date +%s)
if [ "$code" = 200 ] && python3 "$HERE/compare.py" "$OUT/chat.json" "$OUT/expected.txt"; then
	echo "ok   chat completion equals the Linux binary's answer ($((t1 - t0)) s)"
else
	echo "FAIL chat completion ($code): see $OUT/chat.json and $OUT/expected.txt"; fail=1
fi

STREAM=$(printf '%s' "$BODY" | sed 's/}$/, "stream": true}/')
code=$(curl -sS -N -m 600 -H "$AUTH" -H 'Content-Type: application/json' -d "$STREAM" \
       -o "$OUT/chat-stream.txt" -w '%{http_code}' "$URL/v1/chat/completions" || echo 000)
if [ "$code" = 200 ] && grep -q '^data: \[DONE\]' "$OUT/chat-stream.txt"; then
	echo "ok   streamed completion ends with [DONE]"
else
	echo "FAIL streamed completion ($code)"; fail=1
fi
exit $fail
