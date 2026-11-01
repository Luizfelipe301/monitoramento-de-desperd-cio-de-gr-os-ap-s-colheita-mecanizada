# Implementa hashing de senhas e emissão de tokens de acesso de curta duração.

from datetime import datetime, timedelta, timezone  # Gera datas de emissão e expiração em UTC.
from uuid import UUID  # Tipifica identificadores universais incluídos nos tokens.

import jwt  # Assina e valida tokens JSON Web Token.
from pwdlib import PasswordHash  # Aplica hashing de senha com algoritmos modernos.

from app.core.config import JWT_ACCESS_TOKEN_EXPIRE_MINUTES, JWT_SECRET_KEY  # Reutiliza a configuração de autenticação.

password_hasher = PasswordHash.recommended()  # Escolhe automaticamente um algoritmo recomendado, incluindo Argon2.


def hash_password(password: str) -> str:  # Transforma a senha em um hash impossível de reverter.
    return password_hasher.hash(password)  # Persiste somente o hash no banco de dados.


def verify_password(password: str, password_hash: str) -> bool:  # Compara a senha enviada com o hash armazenado.
    return password_hasher.verify(password, password_hash)  # Retorna verdadeiro somente quando a senha corresponde.


def create_access_token(user_id: UUID, tenant_id: UUID, role: str) -> str:  # Assina um token com identidade e tenant do usuário.
    now = datetime.now(timezone.utc)  # Usa um instante UTC independente do fuso do servidor.
    expires_at = now + timedelta(minutes=JWT_ACCESS_TOKEN_EXPIRE_MINUTES)  # Calcula a expiração configurada do token.
    claims = {"sub": str(user_id), "tenant_id": str(tenant_id), "role": role, "iat": now, "exp": expires_at}  # Mantém o escopo do token vinculado à identidade.
    return jwt.encode(claims, JWT_SECRET_KEY, algorithm="HS256")  # Assina o token para detectar alterações no cliente.
