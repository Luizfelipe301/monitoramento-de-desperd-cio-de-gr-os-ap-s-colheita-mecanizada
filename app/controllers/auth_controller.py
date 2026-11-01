# Expõe cadastro, login e gestão de membros limitados ao tenant autenticado.

from fastapi import APIRouter, Depends, status  # Define rotas e injeta dependências de autenticação.
from sqlalchemy.orm import Session  # Tipifica a sessão injetada nas operações de conta.

from app.core.dependencies import get_current_tenant_user  # Exige identidade e escopo tenant para rotas privadas.
from app.database.session import get_session  # Abre uma sessão limitada à requisição HTTP.
from app.schemas.auth import LoginRequest, TenantRegistration, TenantSessionRead, TenantUserCreate, TenantUserRead  # Documenta contratos públicos de autenticação.
from app.models import TenantUser  # Tipifica o usuário cuja sessão já foi revalidada.
from app.services import tenant_auth_service  # Encaminha regras de cadastro e login à camada de serviço.

router = APIRouter(prefix="/auth", tags=["autenticação e tenants"])  # Agrupa rotas de identidade e organizações.


@router.post("/register", response_model=TenantSessionRead, status_code=status.HTTP_201_CREATED)  # Cria uma organização e seu administrador inicial.
def register_tenant(payload: TenantRegistration, session: Session = Depends(get_session)) -> TenantSessionRead:  # Aceita dados de novo tenant sem reutilizar outro escopo.
    return tenant_auth_service.register_tenant(session, payload)  # Cria a organização e devolve a primeira sessão autenticada.


@router.post("/login", response_model=TenantSessionRead)  # Autentica uma conta no tenant indicado.
def login(payload: LoginRequest, session: Session = Depends(get_session)) -> TenantSessionRead:  # Recebe organização, e-mail e senha validados.
    return tenant_auth_service.login(session, payload)  # Devolve token cuja organização vem da associação no banco.


@router.get("/me", response_model=TenantUserRead)  # Devolve somente o perfil vinculado ao token.
def get_current_user_profile(user: TenantUser = Depends(get_current_tenant_user)) -> TenantUserRead:  # Obtém a conta revalidada no tenant em cada requisição.
    return TenantUserRead.model_validate(user)  # Retorna identidade e permissão sem hashes de senha.


@router.post("/users", response_model=TenantUserRead, status_code=status.HTTP_201_CREATED)  # Cria um membro dentro do tenant autenticado.
def create_tenant_user(payload: TenantUserCreate, actor: TenantUser = Depends(get_current_tenant_user), session: Session = Depends(get_session)) -> TenantUserRead:  # Obtém tenant e permissão exclusivamente da identidade validada.
    return tenant_auth_service.create_tenant_user(session, actor, payload)  # Salva o novo membro sob a organização do administrador.
