# Expõe operações HTTP de cadastro e consulta de propriedades.

from fastapi import APIRouter, Depends, status  # Cria rotas e injeta dependências tipadas.
from sqlalchemy.orm import Session  # Tipifica a dependência de banco usada pelas operações.

from app.core.dependencies import get_current_tenant_user  # Requer uma identidade autenticada e vinculada a tenant.
from app.database.session import get_session  # Reutiliza a criação de sessões por requisição.
from app.models import TenantUser  # Tipifica a identidade usada para restringir cada consulta.
from app.schemas.farm import FarmCreate, FarmRead  # Publica contratos validados de entrada e saída.
from app.services import farm_service  # Mantém regras de negócio fora do controller.

router = APIRouter(prefix="/farms", tags=["propriedades"])  # Agrupa operações de propriedades rurais.


@router.post("", response_model=FarmRead, status_code=status.HTTP_201_CREATED)  # Cria uma propriedade com polígono GeoJSON.
def create_farm(payload: FarmCreate, user: TenantUser = Depends(get_current_tenant_user), session: Session = Depends(get_session)) -> FarmRead:  # Deriva o tenant da conta e nunca de um campo enviado pelo cliente.
    return farm_service.create_farm(session, payload, user)  # Responde com área e tenant calculados pelo sistema.


@router.get("", response_model=list[FarmRead])  # Lista propriedades com polígonos e área em hectares.
def list_farms(user: TenantUser = Depends(get_current_tenant_user), session: Session = Depends(get_session)) -> list[FarmRead]:  # Restringe a listagem ao tenant da identidade autenticada.
    return farm_service.list_farms(session, user)  # Delega consulta tenant-scoped à camada de serviço.


@router.get("/{farm_id}", response_model=FarmRead)  # Consulta uma propriedade sem permitir acesso cruzado entre organizações.
def get_farm(farm_id: int, user: TenantUser = Depends(get_current_tenant_user), session: Session = Depends(get_session)) -> FarmRead:  # Usa o identificador autenticado em vez de confiar em um tenant do cliente.
    return farm_service.get_farm(session, farm_id, user)  # Delega a busca restrita à organização autenticada.
