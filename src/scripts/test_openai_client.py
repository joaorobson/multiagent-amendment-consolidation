from experiments.llm import OpenAIClient, prompts
from models import DeliberacoesEmenda
import os
from pydantic import BaseModel

class CalendarEvent(BaseModel):
    name: str
    date: str
    participants: list[str]
 

client = OpenAIClient(api_key=os.environ["OPENAI_API_KEY"], model="gpt-6-luna")

with open("../data/txts/relatorio-1.txt", "r", encoding="utf-8") as f:
    texto_relatorio = f.read()


user_prompt = f"""Extraia a deliberação final de todas as emendas contidas no relatório legislativo abaixo:

<relatorio>
{texto_relatorio}
</relatorio>"""

res = client.call(prompts.SYSTEM_PROMPT_EXTRACAO_EMENDAS_RELATORIO, user_prompt, text_format=DeliberacoesEmenda)
print(res)

user_prompt = f"""Aplique a emenda abaixo sobre o XML do texto inicial, retornando as mudanças estruturadas.
<xml_texto_inicial>
{xml_texto_inicial}
</xml_texto_inicial>

<texto_emenda>
{emenda.texto}
</texto_emenda>

<deliberacao>
{emenda.deliberacao.justificativa if emenda.deliberacao.status == StatusEmenda.APROVADA_PARCIALMENTE else "Aprovada integralmente"}
</deliberacao>
"""
changes = llm_client.call(prompts.SYSTEM_PROMPT_APLICACAO_EMENDAS, user_prompt, response_format=MudancasEmenda)