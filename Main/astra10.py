"""OpenAI defaults shared by CRAFT and the bounded correction loop."""
import os
MODEL='gpt-6.3-astra'
BASE='https://api.openai.com/v1'
CHAT=BASE+'/chat/completions'

def pipeline():
    # Only the isolated CRAFT worker imports the upstream app.
    os.environ['OPENAI_BASE_URL']=BASE
    import app
    from core import llm_client
    llm_client.NEW_API_MODELS.add(MODEL)
    app.MODEL_VLM=MODEL
    return app.get_pipeline(model_pipeline=MODEL,use_kb=False,use_json_ir=True)
