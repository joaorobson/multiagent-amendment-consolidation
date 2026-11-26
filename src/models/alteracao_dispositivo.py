from pydantic import BaseModel, Field
from enum import Enum


class TipoAlteracao(Enum):
    ADITIVA = "Aditiva"
    SUPRESSIVA = "Supressiva"
    MODIFICATIVA = "Modificativa"

class AlteracaoDispositivo(BaseModel):
    tipo: TipoAlteracao = Field(
        description="Tipo da operação na árvore XML: Aditiva, Modificativa ou Supressiva."
    )
    id_lexml: str = Field(
        description="Valor EXATO do atributo 'id' presente no XML do texto inicial."
    )
    paragrafos_xhtml: list[str] = Field(
        default_factory=list,
        description="Lista de parágrafos em texto plano (vazia [] para Supressiva).",
    )

class AlteracoesDispositivo(BaseModel):
    mudancas: list[AlteracaoDispositivo]