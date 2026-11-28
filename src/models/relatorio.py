from datetime import date
from typing import Optional
from pydantic import BaseModel, Field


class Relatorio(BaseModel):
    id: int = Field(description="Identificador único interno do relatório.")
    id_proposicao: int = Field(description="Identificador da proposição associada.")
    id_original: int = Field(description="Identificador original do relatório na fonte legislativa.")
    url_doc: Optional[str] = Field(default=None, description="URL do arquivo do documento do relatório.")
    url_metadados: Optional[str] = Field(default=None, description="URL dos metadados do relatório na API.")
    data_apresentacao: date = Field(description="Data de apresentação do relatório.")
    texto: Optional[str] = Field(default="", description="Texto do relatório")