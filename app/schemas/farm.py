# Define os formatos validados de entrada e saída das propriedades.

from datetime import datetime  # Representa a data de criação retornada pela API.
from typing import Any  # Permite tipar a estrutura GeoJSON flexível.
from uuid import UUID  # Representa identificadores universais de tenant e usuário.

from pydantic import BaseModel, ConfigDict, Field, field_validator  # Valida e documenta os dados HTTP.


class FarmCreate(BaseModel):  # Define os campos aceitos ao cadastrar uma propriedade.
    name: str = Field(min_length=1, max_length=160)  # Exige um nome não vazio e limita seu tamanho.
    owner_name: str = Field(min_length=1, max_length=160)  # Exige a identificação textual do responsável.
    boundary: dict[str, Any] = Field(description="GeoJSON Polygon ou MultiPolygon no sistema de coordenadas WGS 84 (SRID 4326).")  # Documenta o formato espacial esperado pela API.

    @field_validator("boundary")  # Verifica o formato GeoJSON antes de acessar o banco.
    @classmethod  # Declara o validador sem depender de uma instância do esquema.
    def validate_boundary(cls, value: dict[str, Any]) -> dict[str, Any]:  # Restringe a geometria aos polígonos aceitos.
        geometry_type = value.get("type")  # Lê o tipo declarado na geometria recebida.
        if geometry_type not in {"Polygon", "MultiPolygon"}:  # Recusa pontos, linhas e outros tipos não previstos.
            raise ValueError("A geometria deve ser Polygon ou MultiPolygon.")  # Devolve um erro de validação legível.
        if "coordinates" not in value:  # Garante que o GeoJSON contenha coordenadas.
            raise ValueError("A geometria GeoJSON precisa conter coordinates.")  # Evita enviar dados incompletos ao PostGIS.
        if not value["coordinates"]:  # Evita geometrias vazias que não descrevem uma área.
            raise ValueError("A geometria precisa conter ao menos um conjunto de coordenadas.")  # Devolve erro de entrada antes da consulta espacial.
        return value  # Mantém o objeto validado para a camada de serviço.


class FarmRead(BaseModel):  # Define os campos retornados pela API.
    model_config = ConfigDict(from_attributes=True)  # Permite montar a resposta a partir de objetos Python.

    id: int  # Expõe o identificador persistido.
    tenant_id: UUID  # Expõe a organização proprietária para facilitar auditoria do isolamento.
    created_by_user_id: UUID  # Expõe o membro responsável pela criação.
    name: str  # Expõe o nome da propriedade.
    owner_name: str  # Expõe o responsável informado.
    boundary: dict[str, Any]  # Expõe a geometria convertida para GeoJSON.
    area_hectares: float  # Expõe a área calculada espacialmente pelo PostGIS.
    created_at: datetime  # Expõe a data de criação persistida.
