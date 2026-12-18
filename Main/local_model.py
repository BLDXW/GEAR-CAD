"""Opt-in transport for a user-operated local multimodal chat server. No cloud keys."""
import json,base64,http.client

def provider(model,port=8000):
    def call(req,images,limit):
        content=[dict(type='text',text=json.dumps(req))]
        for v,im in zip(req['views'],images,strict=True):
            content.append(dict(type='text',text='view '+v['id']))
            content.append(dict(type='image_url',image_url=dict(url='data:image/png;base64,'+
                base64.b64encode(im).decode('ascii'))))
        conn=http.client.HTTPConnection('127.0.0.1',port,timeout=90)
        try:
            body=json.dumps(dict(model=model,messages=[dict(role='user',content=content)],
                temperature=0,max_tokens=limit,response_format=dict(type='json_object')))
            conn.request('POST','/v1/chat/completions',body,{'Content-Type':'application/json'})
            resp=conn.getresponse()
            if resp.status!=200: raise RuntimeError(resp.status)
            obj=json.loads(resp.read(1024*1024))
            return json.loads(obj['choices'][0]['message']['content']),(obj.get('usage') or {}).get('total_tokens')
        finally: conn.close()
    return call
