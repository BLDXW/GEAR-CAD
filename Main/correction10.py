"""Optional fit-only chat/completions client. No code generation or execution."""
import os,json,base64,http.client,ssl
from urllib.parse import urlsplit

from astra10 import CHAT,MODEL

def settings():
    endpoint=os.getenv('GEAR_CHAT_URL') or CHAT
    if endpoint==CHAT:
        key=os.getenv('OPENAI_API_KEY') or os.getenv('GEAR_KEY')
        model=MODEL
    else:
        # Never forward the default OpenAI credential to a custom endpoint.
        key=os.getenv('GEAR_KEY')
        model=os.getenv('GEAR_MODEL') or MODEL
    if not key: raise ValueError('Missing OPENAI_API_KEY' if endpoint==CHAT else 'Missing GEAR_KEY')
    url=urlsplit(endpoint)
    if (url.scheme!='https' and not (url.scheme=='http' and url.hostname in ('127.0.0.1','localhost','::1'))) or not url.hostname or url.username or url.fragment:
        raise ValueError('Use an HTTPS chat/completions endpoint or local loopback')
    return url,key,model

def provider(request,images):
    url,key,model=settings()
    content=[dict(type='text',text=json.dumps(request,allow_nan=False))]
    for img in images:
        content.append(dict(type='image_url',image_url=dict(url='data:image/png;base64,'+base64.b64encode(img).decode('ascii'))))
    data=json.dumps(dict(model=model,messages=[dict(role='user',content=content)],
                         response_format=dict(type='json_object'))).encode()
    conn=(http.client.HTTPSConnection if url.scheme=='https' else http.client.HTTPConnection)(url.hostname,url.port,timeout=90)
    try:
        conn.request('POST',url.path+('?' + url.query if url.query else ''),data,
                     {'Authorization':'Bearer '+key,'Content-Type':'application/json'})
        res=conn.getresponse()
        if res.status!=200:raise RuntimeError('HTTP '+str(res.status))
        obj=json.loads(res.read(1024*1024))
        return json.loads(obj['choices'][0]['message']['content'])
    finally:
        conn.close()
