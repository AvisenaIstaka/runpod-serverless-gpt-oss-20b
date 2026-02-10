import runpod
import time
import logging
import gc
from vllm import LLM, SamplingParams

# =========================
# CONFIG
# =========================
MODEL_NAME = "openai/gpt-oss-20b"
MAX_MODEL_LEN = 8192

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# =========================
# INIT vLLM
# =========================
logger.info("🚀 Starting vLLM engine")

llm = LLM(
    model=MODEL_NAME,
    dtype="auto",
    trust_remote_code=True,
    tensor_parallel_size=1,      # set >1 kalau multi-GPU
    gpu_memory_utilization=0.9,
    max_model_len=MAX_MODEL_LEN
)

logger.info("✅ vLLM ready")


# =========================
# UTILS
# =========================
def messages_to_prompt(messages):
    """
    Convert OpenAI messages -> plain text prompt
    """
    prompt = ""
    for m in messages:
        role = m["role"]
        content = m["content"]
        prompt += f"<{role}>\n{content}\n</{role}>\n\n"
    prompt += "<assistant>\n"
    return prompt


# =========================
# HANDLER
# =========================
def handler(event):
    """
    OpenAI-compatible /v1/chat/completions
    """

    try:
        data = event["input"]

        # ===== Validate =====
        messages = data.get("messages")
        if not messages:
            return {
                "error": {
                    "message": "Missing `messages` field",
                    "type": "invalid_request_error"
                }
            }

        # ===== Params =====
        temperature = float(data.get("temperature", 0.7))
        top_p = float(data.get("top_p", 0.9))
        max_tokens = min(int(data.get("max_tokens", 512)), 4096)

        sampling_params = SamplingParams(
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens
        )

        # ===== Build prompt =====
        prompt = messages_to_prompt(messages)

        # ===== Generate =====
        outputs = llm.generate([prompt], sampling_params)
        text = outputs[0].outputs[0].text.strip()

        # ===== Cleanup =====
        del outputs
        gc.collect()

        # ===== OpenAI Schema Response =====
        return {
            "id": f"chatcmpl-{int(time.time()*1000)}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": MODEL_NAME,
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": text
                    },
                    "finish_reason": "stop"
                }
            ]
        }

    except Exception as e:
        logger.error("❌ Handler crash", exc_info=True)
        return {
            "error": {
                "message": str(e),
                "type": "server_error"
            }
        }


# =========================
# RUNPOD ENTRY
# =========================
runpod.serverless.start({
    "handler": handler
})
