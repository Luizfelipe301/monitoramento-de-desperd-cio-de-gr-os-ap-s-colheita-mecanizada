# Isola as consultas SQL da camada de serviço de propriedades.

import json  # Converte o objeto GeoJSON em texto para a função espacial do PostGIS.
from uuid import UUID  # Tipifica o tenant e o usuário associados à propriedade.

from geoalchemy2 import Geography  # Permite calcular áreas usando medidas geodésicas.
from sqlalchemy import func, select  # Monta consultas SQL tipadas para o PostgreSQL.
from sqlalchemy.orm import Session  # Tipifica a sessão recebida pela persistência.
from uuid import UUID  # Tipifica o tenant autorizado pelo token.

from app.models.farm import Farm  # Reutiliza a entidade espacial da propriedade.
from app.schemas.farm import FarmCreate  # Reutiliza a validação feita pela camada HTTP.


def _build_farm_statement(tenant_id: UUID, farm_id: int | None = None):  # Centraliza filtros obrigatórios de tenant para consultas de propriedades.
    statement = select(  # Seleciona entidade, geometria GeoJSON e área para todas as respostas.
        Farm,  # Inclui os campos relacionais e de auditoria.
        func.ST_AsGeoJSON(Farm.boundary).label("boundary_geojson"),  # Converte a geometria PostGIS para formato interoperável.
        (func.ST_Area(Farm.boundary.cast(Geography(srid=4326))) / 10000.0).label("area_hectares"),  # Calcula hectares com a área geodésica.
    ).where(Farm.tenant_id == tenant_id)  # Garante que todas as consultas sejam limitadas à organização autenticada.
    if farm_id is not None:  # Acrescenta o identificador somente para consultas de um registro.
        statement = statement.where(Farm.id == farm_id)  # Exige o ID sem remover o filtro obrigatório do tenant.
    return statement.order_by(Farm.id)  # Mantém a ordem estável em listagens e resultados individuais.


def create_farm(session: Session, payload: FarmCreate, tenant_id: UUID, created_by_user_id: UUID) -> Farm:  # Persiste a propriedade dentro do tenant do usuário.
    geometry_json = json.dumps(payload.boundary)  # Serializa GeoJSON para consumo da função espacial.
    boundary = func.ST_Multi(  # Normaliza polígonos para o tipo MULTIPOLYGON da coluna.
        func.ST_SetSRID(func.ST_GeomFromGeoJSON(geometry_json), 4326)  # Define o sistema de coordenadas esperado pelo cadastro.
    )  # Finaliza a expressão espacial que será enviada ao banco.
    is_valid = session.scalar(select(func.ST_IsValid(boundary)))  # Verifica a topologia do polígono usando o PostGIS.
    if not is_valid:  # Impede persistir polígonos cruzados ou espacialmente inválidos.
        raise ValueError("O polígono GeoJSON não é uma geometria espacial válida.")  # Explica a regra geométrica que foi violada.
    farm = Farm(name=payload.name, owner_name=payload.owner_name, boundary=boundary, tenant_id=tenant_id, created_by_user_id=created_by_user_id)  # Associa dados e autor à organização autenticada.
    session.add(farm)  # Agenda a inserção dentro da sessão da requisição.
    session.commit()  # Persiste os dados e valida as restrições do banco.
    session.refresh(farm)  # Carrega os valores gerados pelo banco, como id e data.
    return farm  # Devolve a entidade persistida para a camada de serviço.


def list_farms(session: Session, tenant_id: UUID) -> list[tuple[Farm, str, float]]:  # Lista somente propriedades do tenant autenticado.
    statement = _build_farm_statement(tenant_id)  # Reutiliza a consulta central que exige o tenant autorizado.
    return list(session.execute(statement).all())  # Executa a consulta e materializa as linhas.


def get_farm(session: Session, farm_id: int, tenant_id: UUID) -> tuple[Farm, str, float] | None:  # Busca propriedade somente dentro do tenant autenticado.
    statement = _build_farm_statement(tenant_id, farm_id)  # Reutiliza o filtro tenant antes de localizar o identificador.
    return session.execute(statement).one_or_none()  # Devolve a linha ou indica que o cadastro não existe.
