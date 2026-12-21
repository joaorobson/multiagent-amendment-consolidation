from experiments.llm import OpenAIClient, prompts
from models import DeliberacoesEmenda
import os
from pydantic import BaseModel
from experiments.lexml import LexMLParserWrapper
import pandas as pd
from models import Emenda, DeliberacaoEmenda, StatusEmenda, MudancasEmenda
from experiments.llm.prompts import SYSTEM_PROMPT_APLICACAO_EMENDAS
from experiments.ingestion import TextExtractor

text_extractor = TextExtractor("../data/pdfs", "../data/txts")
emendas = pd.read_parquet("../data/datasets/fake/emendas.parquet")

lexml_parser = LexMLParserWrapper(jar_path="../data/lexml/lexml-parser-projeto-lei-1.15.8-SNAPSHOT-onejar.jar", java_path="java")


with open("../data/txts/proposicao-1.txt", "r", encoding="utf-8") as f:
    texto_inicial = f.read()
xml_txt_inicial = lexml_parser.parse_texto(texto_inicial, opcoes_extras=["--prof-epigrafe-opcional"] )
client = OpenAIClient(api_key=os.environ["OPENAI_API_KEY"], model="gpt-6-luna")


emendas_proposicao = {item["id"]: Emenda(**item) for item in emendas.to_dict(orient="records")}
print(emendas_proposicao)

emendas_proposicao[1].texto = text_extractor.extract_text(f"emenda-1.pdf")
emendas_proposicao[1].deliberacao = DeliberacaoEmenda(
                    id_emenda=1,
                    status=StatusEmenda.APROVADA_PARCIALMENTE,
                    justificativa="Acolhida parcialmente para incorporar rotas acessíveis e sinalização adequada, sem impor exigências gerais relativas a sanitários e demais instalações, consideradas as características de cada equipamento público.",
                )
emenda = emendas_proposicao[1]
user_prompt = f"""Aplique a emenda abaixo sobre o XML do texto inicial, retornando as mudanças estruturadas.
<xml_texto_inicial>
{xml_txt_inicial}
</xml_texto_inicial>

<texto_emenda>
{emenda.texto}
</texto_emenda>

<deliberacao>
{emenda.deliberacao.justificativa if emenda.deliberacao.status == StatusEmenda.APROVADA_PARCIALMENTE else "Aprovada integralmente"}
</deliberacao>
"""
changes = client.call(SYSTEM_PROMPT_APLICACAO_EMENDAS, user_prompt, response_format=MudancasEmenda)
print(changes)