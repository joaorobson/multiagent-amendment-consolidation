from typing import List, Optional
from pydantic import BaseModel, Field

from .alteracao_dispositivo import AlteracaoDispositivo
from .emenda import DeliberacaoEmenda


class TextoConsolidadoBaseline(BaseModel):
    """Saída estruturada da baseline direta (LLM sem decomposição em agentes)."""

    texto_consolidado: str = Field(
        description=(
            "Texto integral consolidado da proposição legislativa após aplicar as emendas "
            "acatadas, em texto plano limpo (sem comentários, sem markdown e sem explicações)."
        )
    )


class RevisaoDeliberacao(BaseModel):
    """Saída do Agente Revisor validando a deliberação extraída do relatório legislativo."""

    aprovado: bool = Field(
        description=(
            "True se todas as emendas mencionadas no relatório estiverem corretamente "
            "classificadas conforme a Conclusão do Voto; False se houver omissões ou erros."
        )
    )
    observacoes: str = Field(
        description=(
            "Diagnóstico objetivo dos problemas encontrados (emendas omitidas, status "
            "divergente da Conclusão do Voto ou falta de detalhamento em aprovação parcial), "
            "ou 'Deliberação validada sem divergências' quando aprovado=True."
        )
    )
    deliberacoes_corrigidas: List[DeliberacaoEmenda] = Field(
        default_factory=list,
        description=(
            "Lista completa e corrigida de deliberações quando aprovado=False (ou vazia "
            "quando aprovado=True e nenhuma correção for necessária)."
        ),
    )


class AlteracaoEmendaRastreada(BaseModel):
    """Vincula uma AlteracaoDispositivo à emenda de origem e à orientação do relator."""

    id_emenda: int = Field(description="ID interno da emenda de origem.")
    num_emenda: int = Field(description="Número da emenda na proposição.")
    justificativa_relator: str = Field(
        default="Aprovada integralmente",
        description="Orientação/justificativa do relator (especialmente relevante em aprovações parciais).",
    )
    texto_emenda: str = Field(
        default="",
        description="Texto original da emenda para suporte a compatibilização e autocorreção.",
    )
    alteracao: AlteracaoDispositivo = Field(
        description="Operação estruturada na árvore LexML."
    )


class ResultadoCompatibilizacao(BaseModel):
    """Saída do Agente Compatibilizador ao conciliar múltiplas emendas sobre o mesmo dispositivo."""

    id_lexml_alvo: str = Field(
        description="ID LexML do dispositivo em conflito que foi compatibilizado."
    )
    justificativa_compatibilizacao: str = Field(
        description="Síntese técnica de como as alterações concorrentes foram conciliadas."
    )
    mudancas_consolidadas: List[AlteracaoDispositivo] = Field(
        description=(
            "Lista final de operações estruturadas (AlteracaoDispositivo) que substitui "
            "o conjunto de alterações conflitantes sobre este dispositivo."
        )
    )


class CorrecaoAlteracao(BaseModel):
    """Saída do Agente Corretor/Emendador ao corrigir uma falha de aplicação no parser LexML."""

    diagnostico: str = Field(
        description="Explicação objetiva da causa do erro (id_lexml inexistente, hierarquia ou rótulo)."
    )
    mudancas_corrigidas: List[AlteracaoDispositivo] = Field(
        description=(
            "Operação(ões) estruturada(s) corrigida(s) pronta(s) para nova aplicação na árvore LexML. "
            "Retorne lista vazia apenas se a alteração for comprovadamente inaplicável ou redundante."
        )
    )


class ResultadoRenumeracao(BaseModel):
    """Saída do Agente Renumerador após a aplicação das emendas aprovadas."""

    precisa_ajuste: bool = Field(
        description=(
            "True se houver inconsistência de numeração (ex.: salto ou duplicidade em artigos, "
            "parágrafos, incisos ou alíneas, 'Parágrafo único.' coexistindo com '§ 1º'/'§ 2º', "
            "ou remissão interna desatualizada); False se a numeração e as remissões já estiverem coerentes."
        )
    )
    justificativa: str = Field(
        description="Resumo técnico dos ajustes de numeração/remissão identificados (ou confirmação de coerência)."
    )
    mudancas: List[AlteracaoDispositivo] = Field(
        default_factory=list,
        description=(
            "Lista de operações cirúrgicas (AlteracaoDispositivo) para renumerar dispositivos "
            "ou atualizar remissões afetadas no XML LexML. Deve ser vazia se precisa_ajuste=False."
        ),
    )


class RevisaoEstruturalLexML(BaseModel):
    """
    Saída do Agente Revisor Estrutural ao corrigir erros reportados pelo log oficial
    do parser LexML (`--write-errors-to-file`: erros de técnica legislativa e validação XSD).
    """

    diagnostico: str = Field(
        description="Análise objetiva das causas dos erros reportados no log do parser LexML."
    )
    mudancas: List[AlteracaoDispositivo] = Field(
        default_factory=list,
        description=(
            "Correções cirúrgicas via AlteracaoDispositivo nos dispositivos que causaram erro "
            "(preferencial para preservar integralmente o restante da norma)."
        ),
    )
    texto_corrigido: Optional[str] = Field(
        default=None,
        description=(
            "Texto integral corrigido da norma (use APENAS quando o erro do parser estiver em "
            "elementos fora da articulação ou não puder ser sanado via AlteracaoDispositivo, "
            "como Ementa/Preâmbulo ou caracteres/aspas quebradas em blocos <Alteracao>). "
            "Deixe null quando `mudancas` for suficiente."
        ),
    )
