# AWS deployment sketch (ECS on Graviton, behind an ALB)

Files: `task-definition.json` (ECS task, ARM64, awsvpc, the server image,
non-root, read-only root filesystem, all capabilities dropped, container
health check, awslogs) and `service.json` (`aws ecs create-service` input
behind an Application Load Balancer target group). Everything in `<...>` is a
placeholder. Untested: none of this has been applied to an AWS account yet.

## Instance choice

Left as a parameter: the capacity provider in `service.json` points at an
Auto Scaling group of Graviton instances whose generation and size are picked
from `make bench-a64` results (1 thread, 16 threads, best thread count). Set
`<TASK_CPU_UNITS>` and `THREADS` together: the engine sizes its pool from the
CPU affinity mask, which ECS CPU units do not restrict, so `THREADS` must be
set explicitly to the vCPUs the task is meant to use (and the task should
reserve that many: 1024 units per vCPU). One task per instance with
`THREADS` = instance vCPUs is the simplest layout. Memory: about 615 MiB of
weights plus about 470 MiB of KV cache at `CTX_LEN=2048`; 2048 MiB leaves
headroom.

## Load balancer

- Target group: target type `ip`, protocol HTTP, port 8080, health check path
  `/readyz`, matcher 200, deregistration delay at least `SHUTDOWN_TIMEOUT`
  (e.g. 30 s), so draining tasks finish their requests.
- ALB idle timeout above the longest gap a client sees: a non-streaming
  request returns only when generation ends, so set it to `REQUEST_TIMEOUT`
  (e.g. 300 s) or use `"stream": true`.
- `stopTimeout` (30 s) is above `SHUTDOWN_TIMEOUT` (25 s): ECS sends SIGTERM,
  the server drains, and only then SIGKILL.

## Scaling

One engine serves one request at a time, so the useful signal is per-task
load: `asmllm_requests_in_flight + asmllm_queue_depth` from `/metrics`.
Publish both to CloudWatch (CloudWatch agent with Prometheus scraping, or an
ADOT collector sidecar) and use Application Auto Scaling target tracking on
their sum averaged over tasks, with a target below 1 (for example 0.7), plus
a step policy on 503 `queue_full` responses (`asmllm_requests_total{code="503"}`).
`ALBRequestCountPerTarget` is a weaker fallback because request durations vary
with `max_tokens`.

## Push the image to ECR

```bash
ACCOUNT=<ACCOUNT_ID> REGION=<REGION> REPO=asm-llm TAG=<TAG>
make image-server WEIGHTS=models/qwen3-0.6b-bf16 TAG=$TAG
aws ecr create-repository --repository-name $REPO --region $REGION --profile <PROFILE>
aws ecr get-login-password --region $REGION --profile <PROFILE> \
  | docker login --username AWS --password-stdin $ACCOUNT.dkr.ecr.$REGION.amazonaws.com
docker tag asm-llm:$TAG-server $ACCOUNT.dkr.ecr.$REGION.amazonaws.com/$REPO:$TAG-server
docker push $ACCOUNT.dkr.ecr.$REGION.amazonaws.com/$REPO:$TAG-server
```

Then, after filling in the placeholders:

```bash
aws ecs register-task-definition --cli-input-json file://deploy/aws/task-definition.json --profile <PROFILE>
aws ecs create-service --cli-input-json file://deploy/aws/service.json --profile <PROFILE>
```

Fargate also runs ARM64 tasks (`requiresCompatibilities: ["FARGATE"]`, a
valid cpu/memory pair, and no `dockerSecurityOptions`), but the Graviton
generation is not selectable there.
