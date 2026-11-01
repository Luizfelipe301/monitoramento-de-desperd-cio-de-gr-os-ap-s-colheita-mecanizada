# Define os contratos validados para cadastro, autenticação e membros do tenant.

import re  # Valida os identificadores legíveis das organizações.
from datetime import datetime  # Representa a data de criação das contas e organizações.
from typing import Literal  # Restringe permissões às funções implementadas.
from uuid import UUID  # Representa identificadores universais de tenant e usuário.

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator  # Valida e documenta os contratos HTTP.


class TenantRegistration(BaseModel):  # Define os dados para criar organização e primeiro administrador.
    tenant_name: str = Field(min_length=2, max_length=160)  # Exige um nome legível para a organização.
    tenant_slug: str = Field(min_length=3, max_length=80)  # Define o identificador usado durante o login.
    full_name: str = Field(min_length=2, max_length=160)  # Exige a identificação do administrador inicial.
    email: EmailStr  # Valida o endereço usado para autenticação dentro da organização.
    password: str = Field(min_length=12, max_length=128)  # Exige uma senha forte para a conta inicial.

    @field_validator("tenant_slug")  # Normaliza e restringe o nome legível da organização.
    @classmethod  # Executa a validação antes de criar modelos persistidos.
    def validate_tenant_slug(cls, value: str) -> str:  # Garante slug minúsculo composto por letras, números e hífens.
        normalized = value.strip().lower()  # Ignora espaços externos e diferenças de capitalização.
        if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", normalized):  # Recusa espaços, sublinhados e separadores repetidos.
            raise ValueError("Use letras minúsculas, números e hífens no identificador da organização.")  # Informa o formato permitido.
        return normalized  # Armazena o identificador já normalizado.

    @field_validator("email")  # Normaliza e-mail para evitar cadastros duplicados por capitalização.
    @classmethod  # Mantém a validação independente de instâncias do esquema.
    def normalize_email(cls, value: EmailStr) -> str:  # Uniformiza o identificador de login.
        return str(value).strip().casefold()  # Armazena o endereço validado em letras minúsculas.


class LoginRequest(BaseModel):  # Define os campos necessários para iniciar uma sessão.
    tenant_slug: str = Field(min_length=3, max_length=80)  # Identifica explicitamente a organização de login.
    email: EmailStr  # Identifica a conta dentro da organização informada.
    password: str = Field(min_length=1, max_length=128)  # Recebe a senha sem guardá-la na resposta.

    @field_validator("tenant_slug")  # Aplica a mesma forma canônica usada no cadastro.
    @classmethod  # Valida o campo sem acessar o banco.
    def normalize_tenant_slug(cls, value: str) -> str:  # Normaliza a chave pública da organização.
        return value.strip().lower()  # Evita falhas de login causadas por capitalização.

    @field_validator("email")  # Aplica a mesma forma canônica usada no cadastro.
    @classmethod  # Valida o campo sem acessar o banco.
    def normalize_email(cls, value: EmailStr) -> str:  # Normaliza o endereço utilizado no login.
        return str(value).strip().casefold()  # Compara logins de forma consistente.


class TenantUserCreate(BaseModel):  # Define os dados de um novo membro adicionado por administrador.
    full_name: str = Field(min_length=2, max_length=160)  # Exige o nome que será exibido à organização.
    email: EmailStr  # Valida o endereço de login do membro.
    password: str = Field(min_length=12, max_length=128)  # Exige senha inicial forte antes do primeiro login.
    role: Literal["member", "admin"] = "member"  # Limita a criação a membros ou administradores do mesmo tenant.

    @field_validator("email")  # Normaliza e-mail para respeitar a unicidade por organização.
    @classmethod  # Valida o endereço sem consultar o banco.
    def normalize_email(cls, value: EmailStr) -> str:  # Retorna o endereço canônico do membro.
        return str(value).strip().casefold()  # Evita duplicação de contas por diferenças de caixa.


class TenantRead(BaseModel):  # Define os dados públicos da organização autenticada.
    model_config = ConfigDict(from_attributes=True)  # Permite construir a resposta a partir do modelo SQLAlchemy.

    id: UUID  # Expõe o identificador da organização.
    name: str  # Expõe o nome legível da organização.
    slug: str  # Expõe a chave usada no login.


class TenantUserRead(BaseModel):  # Define os dados não sensíveis de um membro autenticado.
    model_config = ConfigDict(from_attributes=True)  # Permite construir a resposta a partir do usuário persistido.

    id: UUID  # Expõe o identificador do membro.
    tenant_id: UUID  # Expõe o tenant ao qual este membro pertence.
    full_name: str  # Expõe o nome do membro.
    email: EmailStr  # Expõe o endereço validado da conta.
    role: Literal["owner", "admin", "member"]  # Expõe a permissão atual sem revelar dados de autenticação.
    created_at: datetime  # Expõe o momento de criação da conta.


class TenantSessionRead(BaseModel):  # Define os dados da resposta de cadastro ou login.
    access_token: str  # Devolve o token que autentica as chamadas seguintes.
    token_type: Literal["bearer"] = "bearer"  # Identifica o padrão de envio do token.
    expires_in_seconds: int  # Informa a duração restante configurada para este tipo de token.
    user: TenantUserRead  # Devolve o perfil sem o hash nem a senha.
    tenant: TenantRead  # Devolve o contexto da organização autenticada.
