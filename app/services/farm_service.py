# Aplica regras de negócio às operações de propriedades rurais.

import json  # Converte a geometria retornada pelo banco para um objeto JSON.
from typing import Any  # Tipifica a geometria GeoJSON variável.

from fastapi import HTTPException, status  # Traduz falhas esperadas em respostas HTTP explícitas.
from sqlalchemy.exc import DataError, OperationalError, SQLAlchemyError  # Distingue geometrias inválidas de falhas de conexão.
from sqlalchemy.orm import Session  # Tipifica a sessão recebida pela operação.

from app.models import TenantUser  # Deriva o escopo autorizado do usuário validado.
from app.repositories import farm_repository  # Mantém consultas de banco fora da regra de negócio.
from app.schemas.farm import FarmCreate, FarmRead  # Reutiliza contratos de entrada e saída da API.


def _to_response(row: tuple[Any, str, float]) -> FarmRead:  # Converte uma linha espacial para o esquema HTTP.
    farm, boundary_geojson, area_hectares = row  # Separa entidade e valores calculados pelo PostGIS.
    return FarmRead(  # Valida e constrói a resposta antes de enviá-la ao usuário.
        id=farm.id,  # Inclui o identificador atribuído pelo banco.
        tenant_id=farm.tenant_id,  # Inclui a organização proprietária da propriedade.
        created_by_user_id=farm.created_by_user_id,  # Inclui o membro autenticado que criou o cadastro.
        name=farm.name,  # Inclui o nome armazenado.
        owner_name=farm.owner_name,  # Inclui o responsável informado.
        boundary=json.loads(boundary_geojson),  # Converte o GeoJSON textual para um objeto JSON.
        area_hectares=float(area_hectares),  # Normaliza o tipo numérico calculado pelo PostGIS.
        created_at=farm.created_at,  # Inclui a data criada pelo banco.
    )  # Finaliza a resposta tipada da propriedade.


def create_farm(session: Session, payload: FarmCreate, user: TenantUser) -> FarmRead:  # Cria propriedade sob o tenant do usuário validado.
    try:  # Captura apenas erros conhecidos da camada de persistência.
        farm = farm_repository.create_farm(session, payload, user.tenant_id, user.id)  # Grava tenant e autor vindos da autenticação.
        row = farm_repository.get_farm(session, farm.id, user.tenant_id)  # Reconsulta o registro dentro do mesmo tenant.
    except ValueError as error:  # Traduz a geometria inválida em erro de validação da API.
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(error)) from error  # Explica por que o polígono foi recusado.
    except DataError as error:  # Traduz erros de formato retornados pelo PostGIS em falhas de validação espacial.
        session.rollback()  # Limpa a transação inválida antes de reutilizar a sessão.
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="O GeoJSON não representa uma geometria espacial válida.") from error  # Informa que o polígono precisa ser corrigido.
    except OperationalError as error:  # Identifica falhas de conexão com o banco durante a gravação.
        session.rollback()  # Libera a transação aberta antes de devolver a indisponibilidade.
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Não foi possível acessar o banco de dados.") from error  # Informa a indisponibilidade sem mascarar a causa.
    except SQLAlchemyError:  # Executa a limpeza da sessão sem mascarar a falha original.
        session.rollback()  # Desfaz a transação que falhou antes de devolver a resposta.
        raise  # Preserva o erro original para diagnóstico em vez de classificá-lo incorretamente.
    if row is None:  # Confere se a linha persistida ainda está disponível.
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="A propriedade foi gravada, mas não pôde ser consultada.")  # Evita resposta de sucesso incompleta.
    return _to_response(row)  # Retorna a propriedade com área derivada do PostGIS.


def list_farms(session: Session, user: TenantUser) -> list[FarmRead]:  # Devolve propriedades pertencentes à organização autenticada.
    try:  # Mantém os erros de leitura de banco explícitos.
        rows = farm_repository.list_farms(session, user.tenant_id)  # Nunca consulta dados de outra organização.
    except OperationalError as error:  # Trata falhas de conexão ou indisponibilidade do banco.
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Não foi possível consultar o banco de dados.") from error  # Informa indisponibilidade sem sucesso falso.
    return [_to_response(row) for row in rows]  # Converte cada linha para o contrato HTTP.


def get_farm(session: Session, farm_id: int, user: TenantUser) -> FarmRead:  # Busca uma propriedade dentro do tenant autenticado.
    try:  # Distingue falha de infraestrutura de registro ausente ou não autorizado.
        row = farm_repository.get_farm(session, farm_id, user.tenant_id)  # Constrói consulta com identificador e tenant.
    except OperationalError as error:  # Trata falhas de conexão ou leitura no banco.
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Não foi possível consultar o banco de dados.") from error  # Expõe indisponibilidade sem ocultar a causa.
    if row is None:  # Evita confirmar se um ID pertence a outra organização.
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Propriedade não encontrada.")  # Usa a mesma resposta para recurso inexistente ou fora do tenant.
    return _to_response(row)  # Devolve somente o recurso autorizado.
