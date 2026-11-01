# Valida o token do cliente e resolve o membro ativo dentro do tenant do banco.

from typing import Annotated  # Define aliases reutilizáveis para dependências FastAPI.
from uuid import UUID  # Converte os identificadores assinados no token.

import jwt  # Valida assinatura e expiração de tokens.
from fastapi import Depends, HTTPException, status  # Cria dependências e respostas de autenticação explícitas.
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer  # Documenta autenticação Bearer no OpenAPI.
from sqlalchemy.exc import OperationalError  # Distingue banco indisponível de credenciais inválidas.
from sqlalchemy.orm import Session  # Tipifica a sessão usada para revalidar o usuário.

from app.core.config import JWT_SECRET_KEY  # Reutiliza a chave que assina tokens válidos.
from app.database.session import get_session  # Injeta uma sessão isolada por requisição.
from app.models import TenantUser  # Retorna uma identidade confirmada pelo banco.
from app.repositories import tenant_user_repository  # Restringe a busca por usuário e tenant.

bearer_scheme = HTTPBearer(auto_error=False)  # Permite responder com um erro Bearer uniforme quando o token falta.


def get_current_tenant_user(credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme), session: Session = Depends(get_session)) -> TenantUser:  # Exige token e identidade ativa para operações privadas.
    if credentials is None or credentials.scheme.lower() != "bearer":  # Rejeita chamadas sem um token Bearer válido.
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Autenticação Bearer obrigatória.", headers={"WWW-Authenticate": "Bearer"})  # Orienta o cliente sobre o padrão exigido.
    try:  # Valida assinatura, algoritmo e expiração antes de usar os dados do token.
        claims = jwt.decode(credentials.credentials, JWT_SECRET_KEY, algorithms=["HS256"])  # Impede aceitar tokens assinados por algoritmos não configurados.
        user_id = UUID(claims["sub"])  # Lê o usuário autenticado do assunto assinado.
        tenant_id = UUID(claims["tenant_id"])  # Lê o escopo tenant assinado junto com a identidade.
    except (jwt.InvalidTokenError, KeyError, TypeError, ValueError) as error:  # Rejeita tokens inválidos sem usar seus dados como consulta.
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Token inválido ou expirado.", headers={"WWW-Authenticate": "Bearer"}) from error  # Exige um novo login para prosseguir.
    try:  # Revalida a conta e a organização no banco para aplicar suspensões.
        user = tenant_user_repository.get_active_user(session, user_id, tenant_id)  # Confirma que identidade e tenant correspondem ao token.
    except OperationalError as error:  # Diferencia indisponibilidade de autenticação recusada.
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="O banco de dados está indisponível.") from error  # Evita falhar silenciosamente como login inválido.
    if user is None:  # Recusa usuários removidos, inativos ou de outro tenant.
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Conta ou organização inativa.", headers={"WWW-Authenticate": "Bearer"})  # Exige uma sessão ligada a uma conta ainda ativa.
    return user  # Devolve a identidade cuja organização será usada em todas as operações.


CurrentTenantUser = Annotated[TenantUser, Depends(get_current_tenant_user)]  # Simplifica a declaração de rotas que exigem tenant autenticado.
