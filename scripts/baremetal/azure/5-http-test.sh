#!/bin/sh
# 5-http-test.sh -- the requests against the VM. ENGINE=echo: the answer must
# be the prompt in upper case. Otherwise the chat answer is compared, byte for
# byte, with EXPECTED=file (what the Linux binary printed for the same model,
# PROMPT and MAX_TOKENS; ../out/expected.txt of the EC2 rig is such a file)
# when that is given, and only printed when it is not. Exit status 0 only if
# every check passes.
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
if [ "$code" != 200 ]; then
	echo "FAIL chat completion ($code): see $OUT/chat.json"; fail=1
elif [ "$ENGINE" = echo ]; then
	printf '%s\n' "$PROMPT" | tr '[:lower:]' '[:upper:]' > "$OUT/expected-echo.txt"
	if python3 "$HERE/../compare.py" "$OUT/chat.json" "$OUT/expected-echo.txt"; then
		echo "ok   chat completion is the prompt in upper case ($((t1 - t0)) s)"
	else
		echo "FAIL chat completion: see $OUT/chat.json"; fail=1
	fi
elif [ -n "${EXPECTED:-}" ]; then
	if python3 "$HERE/../compare.py" "$OUT/chat.json" "$EXPECTED"; then
		echo "ok   chat completion equals the Linux binary's answer ($((t1 - t0)) s)"
	else
		echo "FAIL chat completion differs from $EXPECTED: see $OUT/chat.json"; fail=1
	fi
else
	echo "ok   chat completion answered ($((t1 - t0)) s); not compared (no EXPECTED=file):"
	python3 -c 'import json, sys; j = json.load(open(sys.argv[1])); print("    ", j["usage"]); print("    ", j["choices"][0]["message"]["content"])' "$OUT/chat.json"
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
