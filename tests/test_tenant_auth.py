# Verifica emissão de sessão, limites de organização e proteção de rotas.

from datetime import datetime, timezone  # Cria timestamps válidos para entidades de teste.
from uuid import uuid4  # Cria identificadores isolados para cada tenant de teste.

import jwt  # Inspeciona os claims sem alterar o token assinado.
import pytest  # Verifica respostas de erro previsíveis das regras de autenticação.
from fastapi import HTTPException  # Permite conferir erros HTTP lançados pelas regras de negócio.
from fastapi.testclient import TestClient  # Chama rotas diretamente sem servidor externo.
from sqlalchemy.dialects import postgresql  # Compila SQL com as regras do PostgreSQL.

from app.core.config import JWT_SECRET_KEY  # Valida assinatura usando a configuração da aplicação.
from app.core import dependencies  # Substitui a consulta real do token nos testes integrados.
from app.core.security import hash_password, verify_password  # Confirma armazenamento e autenticação usando senhas protegidas.
from app.main import app  # Importa as rotas públicas e privadas montadas.
from app.models import Farm, Tenant, TenantUser  # Constrói entidades locais sem depender de PostGIS.
from app.repositories.farm_repository import _build_farm_statement  # Verifica o filtro central de isolamento tenant.
from app.database.session import get_session  # Substitui somente a abertura de sessão nos testes HTTP.
from app.schemas.auth import LoginRequest, TenantRegistration  # Valida os contratos usados pelo cadastro e login.
from app.services import tenant_auth_service  # Substitui somente a persistência para testar a regra de cadastro.
from app.repositories import farm_repository, tenant_user_repository  # Substitui persistência em testes de rotas integradas.
from app.services.farm_service import _to_response  # Valida o contrato serializado da propriedade.


def test_tenant_registration_creates_owner_and_scoped_token(monkeypatch) -> None:  # Garante que o tenant e token nascem com a mesma identidade.
    tenant_id = uuid4()  # Gera um identificador único para a organização de teste.
    user_id = uuid4()  # Gera um identificador único para a conta administradora.
    tenant = Tenant(id=tenant_id, name="Fazenda Central", slug="fazenda-central")  # Prepara a organização que o repositório simulado retornará.
    owner = TenantUser(id=user_id, tenant_id=tenant_id, full_name="Pessoa Responsável", email="admin@example.com", role="owner", created_at=datetime.now(timezone.utc))  # Prepara o administrador sem uma conexão real.
    def create_tenant_stub(_session, _tenant_name, _tenant_slug, _full_name, _email, password_hash):  # Simula a persistência sem interceptar hashing ou emissão de token.
        assert _session is None  # Confirma que o teste não abriu uma sessão de banco real.
        assert _tenant_name == "Fazenda Central"  # Confirma que o nome é normalizado antes da persistência.
        assert _tenant_slug == "fazenda-central"  # Confirma que o slug é normalizado antes da persistência.
        assert _full_name == "Pessoa Responsável"  # Confirma que o nome do administrador é normalizado.
        assert _email == "admin@example.com"  # Confirma que o e-mail de login é normalizado.
        assert verify_password("Senha-Segura-123", password_hash)  # Confirma que o repositório receberia um hash verificável.
        return tenant, owner  # Devolve entidades pertencentes à mesma organização.
    monkeypatch.setattr(tenant_auth_service.tenant_user_repository, "create_tenant_with_owner", create_tenant_stub)  # Isola a persistência, mantendo a regra de negócio real.
    payload = TenantRegistration(tenant_name=" Fazenda Central ", tenant_slug=" Fazenda-Central ", full_name=" Pessoa Responsável ", email="ADMIN@example.com", password="Senha-Segura-123")  # Exercita normalização do slug, nome e e-mail.
    result = tenant_auth_service.register_tenant(None, payload)  # Executa o serviço sem abrir uma sessão real de banco.
    claims = jwt.decode(result.access_token, JWT_SECRET_KEY, algorithms=["HS256"])  # Lê os claims que o token realmente assinou.
    assert result.tenant.id == tenant_id  # Confirma que a resposta pertence ao tenant criado.
    assert result.user.role == "owner"  # Confirma que a conta inicial recebe o papel administrativo.
    assert claims["tenant_id"] == str(tenant_id)  # Confirma que o token assina o mesmo escopo da resposta.
    assert claims["sub"] == str(user_id)  # Confirma que o token assina o usuário criado.
    assert "password_hash" not in result.user.model_dump()  # Confirma que a resposta pública não expõe o hash da senha.


def test_login_requires_the_correct_organization_and_password(monkeypatch) -> None:  # Garante que as credenciais sempre são verificadas no slug indicado.
    tenant = Tenant(id=uuid4(), name="Fazenda Central", slug="fazenda-central")  # Prepara o tenant retornado pela busca simulada.
    user = TenantUser(id=uuid4(), tenant_id=tenant.id, full_name="Pessoa Responsável", email="admin@example.com", password_hash=hash_password("Senha-Segura-123"), role="owner", created_at=datetime.now(timezone.utc))  # Guarda o hash Argon2 que será verificado pelo login.
    def get_user_stub(session, tenant_slug, email):  # Simula a consulta pela combinação de tenant e e-mail.
        assert session is None  # Confirma que o teste não abre conexão de banco.
        assert tenant_slug == "fazenda-central"  # Confirma que a consulta usa o tenant escolhido no formulário.
        assert email == "admin@example.com"  # Confirma que o e-mail está normalizado antes da busca.
        return user, tenant  # Retorna a conta pertencente à organização correta.
    monkeypatch.setattr(tenant_user_repository, "get_user_for_login", get_user_stub)  # Substitui somente o acesso ao banco.
    payload = LoginRequest(tenant_slug="FAZENDA-CENTRAL", email="ADMIN@example.com", password="Senha-Segura-123")  # Cria login válido com campos em caixa variável.
    result = tenant_auth_service.login(None, payload)  # Executa a regra de autenticação real.
    assert result.user.id == user.id  # Confirma que o token é emitido para a conta localizada.
    with pytest.raises(HTTPException) as error:  # Verifica que uma senha incorreta é recusada explicitamente.
        tenant_auth_service.login(None, LoginRequest(tenant_slug="fazenda-central", email="admin@example.com", password="Senha-Incorreta-123"))  # Repete o login com senha diferente.
    assert error.value.status_code == 401  # Confirma que credenciais inválidas não autenticam.


def test_farm_queries_always_include_authenticated_tenant() -> None:  # Detecta regressões que removeriam o filtro de tenant.
    tenant_id = uuid4()  # Cria o tenant permitido pela identidade autenticada.
    statement = _build_farm_statement(tenant_id, farm_id=57)  # Monta uma consulta individual real do repositório.
    compiled = statement.compile(dialect=postgresql.dialect())  # Compila a consulta para conferir SQL e parâmetros PostgreSQL.
    assert "farms.tenant_id" in str(compiled)  # Confirma que o limite da organização está no SQL.
    assert "farms.id" in str(compiled)  # Confirma que a busca individual também filtra o ID solicitado.
    assert tenant_id in compiled.params.values()  # Confirma que a consulta usa exatamente o UUID autenticado.
    assert 57 in compiled.params.values()  # Confirma que a consulta usa o ID solicitado sem substituir o tenant.


def test_farm_response_includes_tenant_and_creator_ids() -> None:  # Garante que respostas persistidas respeitem o schema tenant-aware.
    tenant_id = uuid4()  # Identifica a organização proprietária da propriedade.
    user_id = uuid4()  # Identifica o membro autenticado que criou a propriedade.
    farm = Farm(id=57, tenant_id=tenant_id, created_by_user_id=user_id, name="Talhão 01", owner_name="Pessoa Responsável", created_at=datetime.now(timezone.utc))  # Prepara a entidade sem conexão com o banco.
    response = _to_response((farm, '{"type":"MultiPolygon","coordinates":[]}', 1.25))  # Converte a linha como faz a API depois da consulta PostGIS.
    assert response.tenant_id == tenant_id  # Confirma que a resposta identifica a organização correta.
    assert response.created_by_user_id == user_id  # Confirma que a resposta identifica o autor correto.


def test_farm_routes_require_a_valid_bearer_token() -> None:  # Garante que clientes anônimos não consultam dados de propriedades.
    client = TestClient(app)  # Cria um cliente local que não precisa iniciar PostgreSQL.
    response = client.get("/api/v1/farms")  # Solicita propriedades sem apresentar identidade.
    assert response.status_code == 401  # Confirma a rejeição antes de qualquer consulta de domínio.
    assert response.headers["www-authenticate"] == "Bearer"  # Orienta o cliente a autenticar sua organização.


def test_api_registers_and_scopes_each_tenant_without_a_database(monkeypatch) -> None:  # Exercita cadastro, token e filtro das rotas usando persistência simulada.
    users_by_id = {}  # Guarda contas de teste para validar tokens emitidos.
    queried_tenant_ids = []  # Registra o tenant recebido por cada consulta de propriedades.
    def create_tenant_stub(session, tenant_name, tenant_slug, full_name, email, password_hash):  # Simula a persistência transacional de uma nova organização.
        assert session is not None  # Confirma que a rota fornece uma sessão ao repositório.
        tenant = Tenant(id=uuid4(), name=tenant_name, slug=tenant_slug, is_active=True)  # Cria organização isolada para cada cadastro HTTP.
        owner = TenantUser(id=uuid4(), tenant_id=tenant.id, tenant=tenant, full_name=full_name, email=email, password_hash=password_hash, role="owner", is_active=True, created_at=datetime.now(timezone.utc))  # Cria o administrador ligado à organização.
        users_by_id[(owner.id, tenant.id)] = owner  # Permite revalidar a identidade assinada pelo token.
        return tenant, owner  # Devolve os registros que o banco normalmente persistiria.
    def get_active_user_stub(session, user_id, tenant_id):  # Simula a consulta que vincula identidade ativa ao tenant.
        assert session is not None  # Confirma que a dependência de autenticação fornece sua sessão.
        return users_by_id.get((user_id, tenant_id))  # Recusa qualquer combinação de usuário e organização não cadastrada.
    def list_farms_stub(session, tenant_id):  # Simula a consulta de propriedades já filtrada pelo tenant.
        assert session is not None  # Confirma que a rota fornece a sessão ao repositório.
        queried_tenant_ids.append(tenant_id)  # Guarda o escopo passado pela camada de serviço.
        return []  # Retorna uma listagem vazia sem precisar iniciar PostGIS.
    monkeypatch.setattr(tenant_user_repository, "create_tenant_with_owner", create_tenant_stub)  # Substitui somente a escrita do cadastro.
    monkeypatch.setattr(dependencies.tenant_user_repository, "get_active_user", get_active_user_stub)  # Substitui a leitura da identidade do token.
    monkeypatch.setattr(farm_repository, "list_farms", list_farms_stub)  # Substitui a leitura espacial mantendo o serviço real.
    monkeypatch.setitem(app.dependency_overrides, get_session, lambda: object())  # Injeta uma sessão inerte, pois os repositórios estão simulados.
    client = TestClient(app)  # Cria um cliente para exercitar as rotas FastAPI reais.
    tenant_tokens = []  # Guarda tokens e IDs usados para comparar o isolamento entre organizações.
    for slug in ("cooperativa-norte", "cooperativa-sul"):  # Cria duas organizações para provar escopos distintos.
        registration = client.post("/api/v1/auth/register", json={"tenant_name": slug, "tenant_slug": slug, "full_name": "Administrador", "email": f"admin@{slug}.example", "password": "Senha-Segura-123"})  # Registra uma organização e seu administrador pela API.
        assert registration.status_code == 201  # Confirma a criação da organização e a emissão da sessão inicial.
        token = registration.json()["access_token"]  # Obtém o token Bearer retornado pelo endpoint de cadastro.
        tenant_id = registration.json()["tenant"]["id"]  # Obtém o UUID de tenant retornado pela API.
        profile = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {token}"})  # Confirma que o token revalida o usuário e seu tenant.
        farms = client.get("/api/v1/farms", headers={"Authorization": f"Bearer {token}"})  # Consulta propriedades usando a identidade recém-criada.
        assert profile.status_code == 200  # Confirma que a sessão está válida.
        assert profile.json()["tenant_id"] == tenant_id  # Confirma que o perfil permanece associado à organização criada.
        assert farms.status_code == 200  # Confirma que o token permite consultar somente a rota autorizada.
        tenant_tokens.append((token, tenant_id))  # Guarda cada escopo para comparar os resultados.
    assert [str(tenant_id) for tenant_id in queried_tenant_ids] == [tenant_id for _, tenant_id in tenant_tokens]  # Prova que cada consulta usa exclusivamente o tenant de seu token.
