"""Optional fit-only chat client. Never executes model-generated code."""
import base64
import http.client
import json
import time
from urllib.parse import urlsplit
from astra10 import config, normalize, begin_call, usage_log, usage_dict


def settings():
    cfg = config(correction=True)
    return urlsplit(cfg.endpoint), cfg.key, cfg.model


def request_json(request, images, *, cap=None, timeout=None):
    cfg = config(correction=True)
    url = urlsplit(cfg.endpoint)
    if request.get('mode') in ('local','rebuild') and 'observations' in request:
        from structural13 import review_messages
        messages=review_messages(request,images)
    else:
        content = [dict(type="text", text="Return a JSON object only. " + json.dumps(request, allow_nan=False))]
        for img in images:
            content.append(dict(type="image_url", image_url=dict(url="data:image/png;base64," +
                                                                base64.b64encode(img).decode("ascii"))))
        messages=[dict(role="user", content=content)]
    payload = dict(model=cfg.model, messages=messages,response_format=dict(type="json_object"))
    if cap is not None:
        payload["max_completion_tokens"] = cap
    data = json.dumps(normalize(cfg, payload, preserve_requested=cap is not None)).encode()
    stage = "correction"
    begin_call(cfg, stage)
    start = time.monotonic()
    conn = (http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection)(
        url.hostname, url.port, timeout=cfg.timeout if timeout is None else min(timeout,cfg.timeout))
    try:
        conn.request("POST", url.path + ("?" + url.query if url.query else ""), data,
                     {"Authorization": "Bearer " + cfg.key, "Content-Type": "application/json"})
        res = conn.getresponse()
        if res.status != 200:
            raise RuntimeError("HTTP " + str(res.status))
        body = res.read(16 * 1024 * 1024 + 1)
        if len(body) > 16 * 1024 * 1024:
            raise RuntimeError("AI response too large")
        obj = json.loads(body)
        choice = obj["choices"][0]
        finish = choice.get("finish_reason")
        usage_log(cfg, stage, "result", usage=usage_dict(obj.get("usage")),
                  returned_model=obj.get("model"), finish_reason=finish,
                  seconds=round(time.monotonic()-start, 3))
        if finish in ("length", "content_filter"):
            raise RuntimeError("AI output incomplete: " + str(finish))
        result = json.loads(choice["message"]["content"])
        if not isinstance(result, dict):
            raise ValueError("AI response must be JSON object")
        return result
    except Exception as exc:
        usage_log(cfg, stage, "error", error=type(exc).__name__, seconds=round(time.monotonic()-start, 3))
        raise
    finally:
        conn.close()


def provider(request, images):
    return request_json(request, images)
