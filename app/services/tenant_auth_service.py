# Implementa cadastro e login sem permitir escolher o tenant de dados pelo cliente.

from fastapi import HTTPException, status  # Traduz falhas esperadas de autenticação em respostas HTTP.
from sqlalchemy.exc import IntegrityError, OperationalError  # Identifica conflitos e indisponibilidade do banco.
from sqlalchemy.orm import Session  # Tipifica a sessão recebida por cada operação.

from app.core.config import JWT_ACCESS_TOKEN_EXPIRE_MINUTES  # Expõe o tempo de vida configurado para o token.
from app.core.security import create_access_token, hash_password, verify_password  # Reutiliza os recursos de senha e token.
from app.models import Tenant, TenantUser  # Tipifica as entidades devolvidas pelo repositório.
from app.repositories import tenant_user_repository  # Mantém as consultas de tenant fora das regras de negócio.
from app.schemas.auth import LoginRequest, TenantRegistration, TenantSessionRead, TenantUserCreate, TenantUserRead  # Valida entradas e respostas de autenticação.


def _build_session_response(tenant: Tenant, user: TenantUser) -> TenantSessionRead:  # Cria o token e o perfil seguros da sessão.
    token = create_access_token(user.id, tenant.id, user.role)  # Assina a identidade e o escopo autorizado.
    return TenantSessionRead(access_token=token, expires_in_seconds=JWT_ACCESS_TOKEN_EXPIRE_MINUTES * 60, user=user, tenant=tenant)  # Devolve o token e os perfis sem hashes de senha.


def register_tenant(session: Session, payload: TenantRegistration) -> TenantSessionRead:  # Provisiona uma organização e seu primeiro administrador.
    try:  # Captura conflitos previsíveis de identificador e e-mail no banco.
        tenant, owner = tenant_user_repository.create_tenant_with_owner(session, payload.tenant_name.strip(), payload.tenant_slug, payload.full_name.strip(), str(payload.email), hash_password(payload.password))  # Cria o tenant e armazena somente o hash.
    except IntegrityError as error:  # Trata identificador de organização duplicado sem vazar detalhes internos do banco.
        session.rollback()  # Restaura a sessão para a próxima requisição.
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Esse identificador de organização já está cadastrado.") from error  # Informa o conflito esperado ao cliente.
    except OperationalError as error:  # Trata indisponibilidade da persistência.
        session.rollback()  # Libera a transação antes de devolver erro HTTP.
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="O banco de dados está indisponível.") from error  # Informa que o serviço deve ser tentado novamente.
    return _build_session_response(tenant, owner)  # Inicia a sessão do primeiro administrador após o cadastro.


def login(session: Session, payload: LoginRequest) -> TenantSessionRead:  # Autentica uma conta dentro do tenant explicitamente informado.
    try:  # Mantém falhas de conectividade explícitas e separadas de credenciais incorretas.
        result = tenant_user_repository.get_user_for_login(session, payload.tenant_slug, str(payload.email))  # Busca exclusivamente a conta daquela organização.
    except OperationalError as error:  # Identifica banco inacessível antes de avaliar as credenciais.
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="O banco de dados está indisponível.") from error  # Informa indisponibilidade sem simular falha de login.
    if result is None or not verify_password(payload.password, result[0].password_hash):  # Usa a mesma resposta para tenant, conta e senha incorretos.
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Organização, e-mail ou senha inválidos.", headers={"WWW-Authenticate": "Bearer"})  # Evita revelar qual campo não corresponde.
    return _build_session_response(result[1], result[0])  # Emite um token vinculado ao tenant encontrado no banco.


def create_tenant_user(session: Session, actor: TenantUser, payload: TenantUserCreate) -> TenantUserRead:  # Adiciona um membro exclusivamente à organização do administrador.
    if actor.role not in {"owner", "admin"}:  # Impede que membros comuns criem ou promovam contas.
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Somente administradores da organização podem adicionar membros.")  # Devolve autorização negada sem realizar gravação.
    try:  # Captura duplicatas de conta dentro do tenant autorizado.
        user = tenant_user_repository.create_tenant_user(session, actor.tenant_id, payload.full_name.strip(), str(payload.email), hash_password(payload.password), payload.role)  # Usa o tenant do administrador, nunca um tenant enviado pelo cliente.
    except IntegrityError as error:  # Trata e-mail que já pertence a outra conta da mesma organização.
        session.rollback()  # Restaura a sessão após a restrição única ser violada.
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Esse e-mail já está cadastrado na organização.") from error  # Informa o conflito sem expor SQL.
    except OperationalError as error:  # Trata indisponibilidade de banco durante o cadastro.
        session.rollback()  # Libera os recursos da sessão que falhou.
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="O banco de dados está indisponível.") from error  # Informa indisponibilidade sem retorno de sucesso falso.
    return TenantUserRead.model_validate(user)  # Remove hash e campos privados do modelo antes da resposta.
