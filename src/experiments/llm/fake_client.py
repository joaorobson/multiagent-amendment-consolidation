import time
from typing import Any, Optional, Type, TypeVar

from models import (
    AlteracaoDispositivo,
    AlteracoesDispositivo,
    AvaliacaoLLM,
    Criterio,
    DeliberacaoEmenda,
    DeliberacoesEmenda,
    StatusEmenda,
    TipoAlteracao,
)
from .base import BaseLLMClient
from .prompts import (
    LLM_AS_A_JUDGE_SYSTEM_PROMPT,
    SYSTEM_PROMPT_EXTRACAO_ALTERACOES_EMENDA,
    SYSTEM_PROMPT_EXTRACAO_EMENDAS_RELATORIO,
)

T = TypeVar("T", bound=Any)


class FakeLLMClient(BaseLLMClient):
    def __init__(
        self,
        sdk_client=None,
        storage=None,
        responses=None,
        model: str = "fake-llm-model",
    ):
        super().__init__(sdk_client, storage)
        self.model = model
        self.responses = responses or {}
        self.call_count = 0

    def call(
        self,
        system_prompt: str,
        user_prompt: str,
        response_format: Optional[Type[T]] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> Any:
        start_time = time.perf_counter()
        self.call_count += 1
        result: Any = None

        if system_prompt == SYSTEM_PROMPT_EXTRACAO_EMENDAS_RELATORIO:
            result = DeliberacoesEmenda(
                deliberacoes=[
                    DeliberacaoEmenda(
                        num_emenda=1,
                        status=StatusEmenda.APROVADA_PARCIALMENTE,
                        justificativa="Acolhida parcialmente para incorporar rotas acessíveis e sinalização adequada, sem impor exigências gerais relativas a sanitários e demais instalações, consideradas as características de cada equipamento público.",
                    ),
                    DeliberacaoEmenda(
                        num_emenda=2,
                        status=StatusEmenda.REJEITADA,
                        justificativa="A ampliação para estabelecimentos privados poderia comprometer a focalização dos recursos públicos e exigiria critérios adicionais de seleção e fiscalização.",
                    ),
                    DeliberacaoEmenda(
                        num_emenda=3,
                        status=StatusEmenda.APROVADA,
                        justificativa="A priorização de Municípios de pequeno porte e localidades vulneráveis permite distribuir os recursos de forma mais equilibrada, direcionando-os às localidades com maiores necessidades.",
                    ),
                    DeliberacaoEmenda(
                        num_emenda=4,
                        status=StatusEmenda.REJEITADA,
                        justificativa="A transferência direta e a flexibilização dos mecanismos de acompanhamento comprometeriam a definição de responsabilidades e o controle da aplicação dos recursos públicos.",
                    ),
                    DeliberacaoEmenda(
                        num_emenda=5,
                        status=StatusEmenda.APROVADA,
                        justificativa="A divulgação de informações sobre projetos, recursos e execução fortalece a transparência, o controle social e a eficiência administrativa.",
                    ),
                    DeliberacaoEmenda(
                        num_emenda=10,
                        status=StatusEmenda.APROVADA,
                        justificativa="Amplia a capacidade de cofinanciamento federativo ao permitir aportes de fundos públicos estaduais, distritais e municipais sem criar despesa obrigatória para a União.",
                    ),
                    DeliberacaoEmenda(
                        num_emenda=11,
                        status=StatusEmenda.APROVADA,
                        justificativa="Articula a modernização física dos espaços com ações de capacitação em gestão, higiene e formalização para comerciantes e permissionários locais.",
                    ),
                    DeliberacaoEmenda(
                        num_emenda=12,
                        status=StatusEmenda.REJEITADA,
                        justificativa="A supressão do parágrafo único do art. 6º enfraqueceria a objetividade dos critérios de priorização para Municípios de pequeno porte e localidades mais vulneráveis.",
                    ),
                ]
            )

        elif system_prompt == SYSTEM_PROMPT_EXTRACAO_ALTERACOES_EMENDA:
            if user_prompt == "1":
                result = AlteracoesDispositivo(
                    mudancas=[
                        AlteracaoDispositivo(
                            tipo=TipoAlteracao.ADITIVA,
                            id_lexml="art4",
                            paragrafos_xhtml=[
                                "Art. 4º-A. Os projetos de modernização apoiados pelo Programa deverão contemplar medidas destinadas a garantir condições adequadas de acessibilidade às pessoas com deficiência ou mobilidade reduzida.",
                                "§ 1º As intervenções deverão observar, conforme a natureza e as características do equipamento público:",
                                "I – implantação ou adequação de rotas acessíveis nas áreas de circulação; e",
                                "II – instalação de sinalização adequada para orientação e identificação dos espaços.",
                                "§ 2º As medidas previstas neste artigo deverão ser consideradas na elaboração do plano de trabalho apresentado pelo ente federativo participante.",
                            ],
                        )
                    ]
                )
            elif user_prompt == "3":
                result = AlteracoesDispositivo(
                    mudancas=[
                        AlteracaoDispositivo(
                            tipo=TipoAlteracao.MODIFICATIVA,
                            id_lexml="art6_cpt_inc5",
                            paragrafos_xhtml=[
                                "V - prioridade para projetos apresentados por Municípios de pequeno porte e por localidades que apresentem indicadores de maior vulnerabilidade socioeconômica.",
                            ],
                        ),
                        AlteracaoDispositivo(
                            tipo=TipoAlteracao.ADITIVA,
                            id_lexml="art6",
                            paragrafos_xhtml=[
                                "Parágrafo único. Na aplicação do critério previsto no inciso VI, deverão ser considerados, entre outros fatores, o porte populacional do Município, os indicadores sociais e econômicos disponíveis e a necessidade de recuperação da infraestrutura dos equipamentos públicos abrangidos pelo Programa.",
                            ],
                        ),
                    ]
                )
            elif user_prompt == "5":
                result = AlteracoesDispositivo(
                    mudancas=[
                        AlteracaoDispositivo(
                            tipo=TipoAlteracao.ADITIVA,
                            id_lexml="art9",
                            paragrafos_xhtml=[
                                "Art. 9º-A. O órgão federal responsável pela coordenação do Programa deverá assegurar a transparência e a publicidade das informações relativas aos projetos apoiados.",
                                "§ 1º Deverão ser disponibilizadas, em meio eletrônico de acesso público, no mínimo, as seguintes informações:",
                                "I – identificação dos entes federativos e dos equipamentos públicos beneficiados;",
                                "II – descrição dos projetos selecionados;",
                                "III – valores dos recursos destinados a cada projeto;",
                                "IV – cronogramas previstos para execução das ações;",
                                "V – estágio de execução física e financeira dos projetos; e",
                                "VI – resultados alcançados com a implementação das intervenções.",
                                "§ 2º As informações de que trata o § 1º deverão ser atualizadas periodicamente, conforme periodicidade definida em regulamento.",
                                "§ 3º O órgão coordenador deverá elaborar e divulgar relatório anual consolidado sobre a execução do Programa, contendo informações sobre os recursos aplicados, os projetos concluídos e os resultados obtidos.",
                            ],
                        )
                    ]
                )
            elif user_prompt == "10":
                result = AlteracoesDispositivo(
                    mudancas=[
                        AlteracaoDispositivo(
                            tipo=TipoAlteracao.MODIFICATIVA,
                            id_lexml="art8_cpt_inc3",
                            paragrafos_xhtml=[
                                "III – doações e contribuições de pessoas físicas ou jurídicas;",
                            ],
                        ),
                        AlteracaoDispositivo(
                            tipo=TipoAlteracao.MODIFICATIVA,
                            id_lexml="art8_cpt_inc4",
                            paragrafos_xhtml=[
                                "IV – outras fontes previstas em lei; e",
                            ],
                        ),
                        AlteracaoDispositivo(
                            tipo=TipoAlteracao.ADITIVA,
                            id_lexml="art8_cpt_inc4",
                            paragrafos_xhtml=[
                                "V – recursos oriundos de fundos públicos estaduais, distritais e municipais destinados ao desenvolvimento econômico, urbano ou regional, observada a legislação específica de cada ente federativo.",
                            ],
                        ),
                    ]
                )
            elif user_prompt == "11":
                result = AlteracoesDispositivo(
                    mudancas=[
                        AlteracaoDispositivo(
                            tipo=TipoAlteracao.ADITIVA,
                            id_lexml="art10",
                            paragrafos_xhtml=[
                                "Art. 10-A. O Programa Nacional de Modernização de Feiras e Mercados Públicos promoverá ações de capacitação técnica e gerencial destinadas aos feirantes, permissionários, trabalhadores e gestores dos equipamentos públicos apoiados.",
                                "Parágrafo único. As ações de que trata o caput contemplarão, prioritariamente:",
                                "I – boas práticas de manipulação, higiene, armazenamento e conservação de alimentos;",
                                "II – gestão financeira, formalização de empreendimentos e organização associativa; e",
                                "III – atendimento ao público, acessibilidade e uso de ferramentas digitais de comercialização.",
                            ],
                        )
                    ]
                )

        elif system_prompt == LLM_AS_A_JUDGE_SYSTEM_PROMPT:
            result = AvaliacaoLLM(
                fidelidade_normativa=Criterio(
                    justificativa="O texto gerado preserva o sentido jurídico e as remissões da referência.",
                    nota=5,
                ),
                completude_consolidacao=Criterio(
                    justificativa="Todas as emendas aprovadas foram incorporadas; pequena divergência redacional em um inciso.",
                    nota=4,
                ),
                preservacao_inalterados=Criterio(
                    justificativa="Dispositivos não alterados permaneceram intactos.",
                    nota=5,
                ),
                integridade_estrutural=Criterio(
                    justificativa="Hierarquia de artigos, parágrafos e incisos mantida corretamente.",
                    nota=5,
                ),
                tecnica_legislativa=Criterio(
                    justificativa="Pequeno desvio de pontuação/formatação em relação à referência.",
                    nota=4,
                ),
                resumo_erros="Pequena divergência redacional e de pontuação (resposta mockada).",
            )

        latency_ms = (time.perf_counter() - start_time) * 1000.0

        self._save_trace(
            model=self.model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            raw_response=result if result is not None else "",
            metadata=metadata,
            parsed_ok=result is not None,
            error_msg=None if result is not None else "Mock não encontrado para o prompt informado.",
            prompt_tokens=0,
            completion_tokens=0,
            latency_ms=latency_ms,
        )

        return result