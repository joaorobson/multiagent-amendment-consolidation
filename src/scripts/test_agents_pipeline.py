"""
Teste rápido de regressão para o LexMLTreeEditor e os subgrafos LangGraph
(DeliberationGraph e ConsolidationGraph) sem consumir chamadas de API.
"""
from datetime import date, datetime
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from experiments.agents import MultiAgentManager
from experiments.lexml import LexMLTreeEditor
from experiments.llm.base import BaseLLMClient
from experiments.llm.prompts import (
    SYSTEM_PROMPT_COMPATIBILIZADOR,
    SYSTEM_PROMPT_CORRETOR_XML_LEXML,
    SYSTEM_PROMPT_EXTRACAO_ALTERACOES_EMENDA,
    SYSTEM_PROMPT_EXTRACAO_EMENDAS_RELATORIO,
    SYSTEM_PROMPT_RENUMERADOR,
    SYSTEM_PROMPT_REVISOR_DELIBERACAO,
    SYSTEM_PROMPT_REVISOR_XML_LEXML,
)
from models import (
    AlteracaoDispositivo,
    AlteracoesDispositivo,
    CorrecaoAlteracao,
    DeliberacaoEmenda,
    DeliberacoesEmenda,
    Emenda,
    Relatorio,
    ResultadoCompatibilizacao,
    ResultadoRenumeracao,
    RevisaoDeliberacao,
    RevisaoEstruturalLexML,
    StatusEmenda,
    TipoAlteracao,
)


class MockLexMLParser:
    def __init__(self) -> None:
        self.validation_calls = 0

    def parse_articulacao(self, texto):
        first = texto[0] if isinstance(texto, list) else texto
        if first.startswith("Art. 34"):
            return (
                '<Articulacao><Artigo id="art34"><Rotulo>Art. 34.</Rotulo>'
                '<Caput id="art34_cpt"><p>Novo art 34.</p></Caput></Artigo></Articulacao>'
            )
        if first.startswith("Parágrafo único."):
            return (
                '<Articulacao><Paragrafo id="par1u"><Rotulo>Parágrafo único.</Rotulo>'
                "<p>Texto parágrafo.</p></Paragrafo></Articulacao>"
            )
        if first.startswith("I -"):
            return (
                '<Articulacao><Inciso id="inc1"><Rotulo>I –</Rotulo>'
                "<p>Inciso compatibilizado.</p></Inciso></Articulacao>"
            )
        if first.startswith("Art. 2º"):
            return (
                '<Articulacao><Artigo id="art2"><Rotulo>Art. 2º</Rotulo>'
                '<Caput id="art2_cpt"><p>Corrigido.</p></Caput></Artigo></Articulacao>'
            )
        return "<Articulacao><p>Sem rotulo</p></Articulacao>"

    def parse_texto_com_erros(self, texto, **kwargs):
        self.validation_calls += 1
        if self.validation_calls == 1:
            return (
                '<LexML xmlns="http://www.lexml.gov.br/1.0"><ProjetoNorma><Norma><Articulacao>'
                '<Artigo id="art1"><Rotulo>Art. 1º</Rotulo><Caput id="art1_cpt"><p>A</p></Caput></Artigo>'
                "</Articulacao></Norma></ProjetoNorma></LexML>",
                [
                    "Problem type = [16: Elemento da articulação não reconhecido, "
                    "categoria: [1: Erro de técnica legislativa]], "
                    "msg = Some(Text Paragraph: ?art. 2º texto quebrado)"
                ],
            )
        return (
            '<LexML xmlns="http://www.lexml.gov.br/1.0"><ProjetoNorma><Norma><Articulacao>'
            '<Artigo id="art1"><Rotulo>Art. 1º</Rotulo><Caput id="art1_cpt"><p>A</p></Caput></Artigo>'
            '<Artigo id="art2"><Rotulo>Art. 2º</Rotulo><Caput id="art2_cpt"><p>Corrigido.</p></Caput></Artigo>'
            "</Articulacao></Norma></ProjetoNorma></LexML>",
            [],
        )


class ScriptedLLM(BaseLLMClient):
    def __init__(self) -> None:
        super().__init__(sdk_client=None, storage=None)
        self.calls: list[str] = []

    def call(self, system_prompt, user_prompt, response_format=None, metadata=None, use_cache=True):
        etapa = (metadata or {}).get("etapa", "")
        self.calls.append(etapa)
        if system_prompt == SYSTEM_PROMPT_EXTRACAO_EMENDAS_RELATORIO:
            return DeliberacoesEmenda(
                deliberacoes=[
                    DeliberacaoEmenda(
                        num_emenda=1,
                        status=StatusEmenda.APROVADA,
                        justificativa="Aprovada integralmente.",
                    )
                ]
            )
        if system_prompt == SYSTEM_PROMPT_REVISOR_DELIBERACAO:
            return RevisaoDeliberacao(
                aprovado=False,
                observacoes="Faltou a emenda 2 aprovada na Conclusão do Voto.",
                deliberacoes_corrigidas=[
                    DeliberacaoEmenda(num_emenda=1, status=StatusEmenda.APROVADA, justificativa="Ok"),
                    DeliberacaoEmenda(num_emenda=2, status=StatusEmenda.APROVADA, justificativa="Acolhida"),
                ],
            )
        if system_prompt == SYSTEM_PROMPT_EXTRACAO_ALTERACOES_EMENDA:
            if (metadata or {}).get("id_emenda") == 101:
                return AlteracoesDispositivo(
                    mudancas=[
                        AlteracaoDispositivo(
                            tipo=TipoAlteracao.MODIFICATIVA,
                            id_lexml="art1_cpt_inc1",
                            paragrafos_xhtml=["I - versão A."],
                        ),
                        AlteracaoDispositivo(
                            tipo=TipoAlteracao.ADITIVA,
                            id_lexml="art999",
                            paragrafos_xhtml=["Parágrafo único. Texto."],
                        ),
                    ]
                )
            return AlteracoesDispositivo(
                mudancas=[
                    AlteracaoDispositivo(
                        tipo=TipoAlteracao.MODIFICATIVA,
                        id_lexml="art1_cpt_inc1",
                        paragrafos_xhtml=["I - versão B."],
                    )
                ]
            )
        if system_prompt == SYSTEM_PROMPT_COMPATIBILIZADOR:
            return ResultadoCompatibilizacao(
                id_lexml_alvo="art1_cpt_inc1",
                justificativa_compatibilizacao="Alterações A e B conciliadas.",
                mudancas_consolidadas=[
                    AlteracaoDispositivo(
                        tipo=TipoAlteracao.MODIFICATIVA,
                        id_lexml="art1_cpt_inc1",
                        paragrafos_xhtml=["I - Inciso compatibilizado."],
                    )
                ],
            )
        if system_prompt == SYSTEM_PROMPT_CORRETOR_XML_LEXML:
            assert "ID_NOT_FOUND" in user_prompt
            return CorrecaoAlteracao(
                diagnostico="ID art999 não existe; alvo correto é art1.",
                mudancas_corrigidas=[
                    AlteracaoDispositivo(
                        tipo=TipoAlteracao.ADITIVA,
                        id_lexml="art1",
                        paragrafos_xhtml=["Parágrafo único. Texto."],
                    )
                ],
            )
        if system_prompt == SYSTEM_PROMPT_RENUMERADOR:
            return ResultadoRenumeracao(
                precisa_ajuste=False,
                justificativa="Numeração consistente.",
                mudancas=[],
            )
        if system_prompt == SYSTEM_PROMPT_REVISOR_XML_LEXML:
            assert "Problem type = [16:" in user_prompt
            return RevisaoEstruturalLexML(
                diagnostico="Corrigido rótulo quebrado ?art. 2º.",
                mudancas=[
                    AlteracaoDispositivo(
                        tipo=TipoAlteracao.ADITIVA,
                        id_lexml="art1",
                        paragrafos_xhtml=["Art. 2º Corrigido."],
                    )
                ],
            )
        raise AssertionError(f"Prompt inesperado: {etapa}")


def main() -> None:
    mock_parser = MockLexMLParser()
    editor = LexMLTreeEditor(mock_parser)

    # 1. Prefixação em agrupadores (Secao -> Artigo não pode virar sec6_art34)
    xml_secao = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<LexML xmlns="http://www.lexml.gov.br/1.0"><ProjetoNorma><Norma><Articulacao>'
        '<Secao id="sec6"><Rotulo>Seção VI</Rotulo>'
        '<Artigo id="art33"><Rotulo>Art. 33.</Rotulo><Caput id="art33_cpt"><p>Old</p></Caput></Artigo>'
        "</Secao></Articulacao></Norma></ProjetoNorma></LexML>"
    )
    res = editor.apply_change(
        AlteracaoDispositivo(
            tipo=TipoAlteracao.ADITIVA,
            id_lexml="art33",
            paragrafos_xhtml=["Art. 34. Novo."],
        ),
        xml_secao,
    )
    assert res.success and 'id="art34"' in res.xml and 'id="sec6_art34"' not in res.xml

    # 2. Subgrafo de deliberação com revisão
    llm = ScriptedLLM()
    manager = MultiAgentManager(llm, mock_parser)
    delib_state = manager.deliberation_graph.invoke(
        {
            "report": Relatorio(
                id=1,
                id_proposicao=1,
                id_original=1,
                data_apresentacao=date(2026, 1, 1),
                texto="Emendas 1 e 2 aprovadas.",
            ),
            "expected_amendment_numbers": [1, 2],
            "deliberacoes": [],
            "review_feedback": "",
            "approved": False,
            "attempt": 0,
            "max_retries": 2,
            "revisions_count": 0,
            "audit_log": [],
        }
    )
    assert len(delib_state["deliberacoes"]) == 2
    assert delib_state["revisions_count"] == 1

    # 3. Subgrafo completo de consolidação
    base_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<LexML xmlns="http://www.lexml.gov.br/1.0"><ProjetoNorma><Norma><Articulacao>'
        '<Artigo id="art1"><Rotulo>Art. 1º</Rotulo>'
        '<Caput id="art1_cpt"><p>Caput</p><Inciso id="art1_cpt_inc1"><Rotulo>I –</Rotulo><p>Old</p></Inciso></Caput>'
        "</Artigo></Articulacao></Norma></ProjetoNorma></LexML>"
    )
    em1 = Emenda(
        id=101, id_proposicao=1, numero=1,
        data_apresentacao=datetime(2026, 1, 1), id_original=1, texto="Emenda 1"
    )
    em2 = Emenda(
        id=102, id_proposicao=1, numero=2,
        data_apresentacao=datetime(2026, 1, 1), id_original=2, texto="Emenda 2"
    )
    _ = manager.apply_amendments(base_xml, [em1, em2], tipo_norma="lei")

    stats = manager.last_execution_stats
    assert stats["conflicts_detected"] == 1
    assert stats["conflicts_resolved"] == 1
    assert stats["apply_retries_succeeded"] == 1
    assert stats["lexml_errors_initial"] == 1
    assert stats["lexml_errors_final"] == 0
    assert stats["xml_revisions_attempted"] == 1
    print("TODOS OS TESTES DA ARQUITETURA MULTIAGENTE PASSARAM:", stats)


if __name__ == "__main__":
    main()
