import json
import os
from experiments.eval import LLMAsAJudgeEvaluator
from experiments.lexml import LexMLParserWrapper
from experiments.llm import OpenAIClient

MAX_ARTIGOS_SEM_CHUNK = 10
CHUNK_SIZE = 2
CRITERIOS = [
    "fidelidade_normativa",
    "completude_consolidacao",
    "preservacao_inalterados",
    "integridade_estrutural",
    "tecnica_legislativa",
]


def resultado_bloco_identico() -> dict:
    res = {
        c: {"justificativa": "Bloco textualmente idêntico à referência.", "nota": 5}
        for c in CRITERIOS
    }
    res["resumo_erros"] = "Nenhum desvio relevante"
    res["nota_media"] = 5.0
    return res


def media_ponderada(itens: list[tuple[dict, int]], criterio: str) -> float:
    total = sum(peso for _, peso in itens)
    return round(sum(r[criterio]["nota"] * peso for r, peso in itens) / total, 4)


client = OpenAIClient(api_key=os.environ["OPENAI_API_KEY"], model="gpt-6-luna")
llm_judge = LLMAsAJudgeEvaluator("LLM-as-a-judge", client)
lexml_parser = LexMLParserWrapper(
    jar_path="../data/lexml/lexml-parser-projeto-lei-1.15.8-SNAPSHOT-onejar.jar",
    java_path="java",
)

with open("../data/lexml/out_ref.xml", "r", encoding="utf-8") as f:
    xml_ref = f.read()

with open("../data/lexml/out_openai.xml", "r", encoding="utf-8") as f:
    xml = f.read()

txts, txts_ref = lexml_parser.alinhar_artigos(xml, xml_ref)
if not txts:
    raise ValueError("Nenhum artigo encontrado para avaliação.")

# 1. Limiar híbrido: avalia inteiro se a norma for curta; fatia se for longa
tamanho_bloco = len(txts) if len(txts) <= MAX_ARTIGOS_SEM_CHUNK else CHUNK_SIZE

todos_blocos: list[tuple[dict, int]] = []
blocos_divergentes: list[tuple[dict, int]] = []

for i in range(0, len(txts), tamanho_bloco):
    bloco_gerado = txts[i : i + tamanho_bloco]
    bloco_ref = txts_ref[i : i + tamanho_bloco]
    peso = len(bloco_gerado)

    # 2. Pula chamada à API se o bloco for 100% idêntico
    if bloco_gerado == bloco_ref:
        res = resultado_bloco_identico()
        todos_blocos.append((res, peso))
        continue

    txt_chunk = "\n\n".join(t if t else "[ARTIGO AUSENTE]" for t in bloco_gerado)
    txt_ref_chunk = "\n\n".join(t if t else "[ARTIGO AUSENTE]" for t in bloco_ref)

    res = llm_judge.eval(txt_chunk, txt_ref_chunk)
    todos_blocos.append((res, peso))
    blocos_divergentes.append((res, peso))

# 3. Agregação: média ponderada global, nota mínima e média apenas dos blocos divergentes
media_global = {c: media_ponderada(todos_blocos, c) for c in CRITERIOS}
media_global["nota_media"] = round(sum(media_global.values()) / len(CRITERIOS), 4)

nota_minima = {c: min(r[c]["nota"] for r, _ in todos_blocos) for c in CRITERIOS}
nota_minima["nota_media"] = min(r["nota_media"] for r, _ in todos_blocos)

if blocos_divergentes:
    media_divergentes = {c: media_ponderada(blocos_divergentes, c) for c in CRITERIOS}
    media_divergentes["nota_media"] = round(
        sum(media_divergentes.values()) / len(CRITERIOS), 4
    )
else:
    media_divergentes = None

resultado_final = {
    "total_artigos": len(txts),
    "total_blocos": len(todos_blocos),
    "blocos_identicos": len(todos_blocos) - len(blocos_divergentes),
    "blocos_divergentes": len(blocos_divergentes),
    "media_global": media_global,
    "media_divergentes": media_divergentes,
    "nota_minima": nota_minima,
    "detalhes_blocos": [r for r, _ in todos_blocos],
}

print(json.dumps(resultado_final, indent=2, ensure_ascii=False))