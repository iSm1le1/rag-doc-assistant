import json
from typing import AsyncIterator

import httpx

from app.config import settings
from app.models import ChatMessage, Citation, RetrievalHit

SYSTEM_PROMPT = """你是一个严谨的 AI 知识库问答助手。请严格遵循以下规则：
1. 仅根据下方提供的【参考片段】回答用户问题，不要编造未在片段中出现的数据或结论。
2. 回答中的关键事实必须标注引用来源，格式为 [来源: 文件名#页码]。
3. 如果【参考片段】中没有足够信息回答该问题，请明确说明“当前知识库中未找到相关依据”。"""


def build_citations(hits: list[RetrievalHit]) -> list[Citation]:
    return [
        Citation(
            chunk_id=hit.chunk.chunk_id,
            filename=hit.chunk.filename,
            page=hit.chunk.page,
            score=hit.score,
            snippet=hit.chunk.content[:180] + ("..." if len(hit.chunk.content) > 180 else ""),
        )
        for hit in hits
    ]


def _build_messages(query: str, hits: list[RetrievalHit], history: list[ChatMessage]) -> list[dict[str, str]]:
    if hits:
        context_blocks = [
            f"[片段 {i}] 来源: {h.chunk.filename}#P{h.chunk.page}\n{h.chunk.content}"
            for i, h in enumerate(hits, start=1)
        ]
        context_text = "\n\n".join(context_blocks)
    else:
        context_text = "（无匹配参考片段）"

    messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    for msg in history[-6:]:
        messages.append({"role": msg.role, "content": msg.content})
    messages.append(
        {
            "role": "user",
            "content": f"【参考片段】\n{context_text}\n\n【用户问题】\n{query}",
        }
    )
    return messages


def _fallback_answer(query: str, hits: list[RetrievalHit]) -> str:
    if not hits:
        return "当前知识库中未找到与您问题相关的文档片段，请先上传相关技术文档后再试。"
    lines = ["（离线检索模式：未配置 LLM_API_KEY，以下为基于最高相关性片段整理的回答摘要）\n"]
    for hit in hits[:2]:
        lines.append(
            f"- 根据 [来源: {hit.chunk.filename}#{hit.chunk.page}]：{hit.chunk.content}"
        )
    return "\n".join(lines)


def is_llm_configured() -> bool:
    return bool(settings.llm_api_key and settings.llm_api_key != "your_api_key_here")


async def generate_answer(
    query: str,
    hits: list[RetrievalHit],
    history: list[ChatMessage],
) -> tuple[str, bool]:
    """Generate a grounded answer using an OpenAI-compatible LLM API or local fallback."""
    if not is_llm_configured():
        return _fallback_answer(query, hits), False

    url = settings.llm_base_url.rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {settings.llm_api_key}"}
    payload = {
        "model": settings.llm_model,
        "messages": _build_messages(query, hits, history),
        "temperature": 0.2,
    }

    async with httpx.AsyncClient(timeout=45.0) as client:
        resp = await client.post(url, json=payload, headers=headers)
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"], True


async def stream_answer(
    query: str,
    hits: list[RetrievalHit],
    history: list[ChatMessage],
) -> AsyncIterator[str]:
    """Yield SSE-formatted chunks for streaming responses."""
    citations = [c.model_dump() for c in build_citations(hits)]
    yield f"event: citations\ndata: {json.dumps(citations, ensure_ascii=False)}\n\n"

    if not is_llm_configured():
        text = _fallback_answer(query, hits)
        for i in range(0, len(text), 24):
            chunk = text[i : i + 24]
            yield f"event: token\ndata: {json.dumps({'token': chunk}, ensure_ascii=False)}\n\n"
        yield "event: done\ndata: {}\n\n"
        return

    url = settings.llm_base_url.rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {settings.llm_api_key}"}
    payload = {
        "model": settings.llm_model,
        "messages": _build_messages(query, hits, history),
        "temperature": 0.2,
        "stream": True,
    }

    async with httpx.AsyncClient(timeout=60.0) as client:
        async with client.stream("POST", url, json=payload, headers=headers) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line or not line.startswith("data:"):
                    continue
                raw = line[5:].strip()
                if raw == "[DONE]":
                    break
                try:
                    delta = json.loads(raw)["choices"][0]["delta"].get("content", "")
                    if delta:
                        yield f"event: token\ndata: {json.dumps({'token': delta}, ensure_ascii=False)}\n\n"
                except Exception:
                    continue
    yield "event: done\ndata: {}\n\n"
