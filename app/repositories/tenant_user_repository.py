# Isola gravação e consultas de contas e organizações do restante da aplicação.

from uuid import UUID  # Tipifica identificadores de tenant e usuário.

from sqlalchemy import select  # Monta consultas SQLAlchemy tipadas.
from sqlalchemy.orm import Session  # Tipifica a sessão de banco compartilhada pela requisição.

from app.models import Tenant, TenantUser  # Reutiliza entidades persistidas sem duplicar os contratos.


def create_tenant_with_owner(session: Session, tenant_name: str, tenant_slug: str, full_name: str, email: str, password_hash: str) -> tuple[Tenant, TenantUser]:  # Cria um tenant e seu administrador em uma transação.
    tenant = Tenant(name=tenant_name, slug=tenant_slug)  # Prepara a nova organização.
    session.add(tenant)  # Agenda a inserção da organização.
    session.flush()  # Gera o UUID do tenant antes de criar o membro relacionado.
    owner = TenantUser(tenant_id=tenant.id, full_name=full_name, email=email, password_hash=password_hash, role="owner")  # Prepara o administrador pertencente à nova organização.
    session.add(owner)  # Agenda a inserção da conta inicial.
    session.commit()  # Persiste ambos os registros atomicamente.
    session.refresh(tenant)  # Carrega os valores gerados pelo banco para o tenant.
    session.refresh(owner)  # Carrega os valores gerados pelo banco para a conta.
    return tenant, owner  # Devolve a organização e o administrador persistidos.


def get_user_for_login(session: Session, tenant_slug: str, email: str) -> tuple[TenantUser, Tenant] | None:  # Localiza uma conta no tenant indicado pelo login.
    statement = select(TenantUser, Tenant).join(Tenant, TenantUser.tenant_id == Tenant.id).where(Tenant.slug == tenant_slug, TenantUser.email == email, Tenant.is_active.is_(True), TenantUser.is_active.is_(True))  # Restringe a consulta à organização e conta ativas.
    row = session.execute(statement).one_or_none()  # Executa a busca sem revelar quais credenciais foram encontradas.
    return (row[0], row[1]) if row is not None else None  # Devolve as entidades autenticadas ou nenhuma correspondência.


def get_active_user(session: Session, user_id: UUID, tenant_id: UUID) -> TenantUser | None:  # Valida que a identidade ainda pertence ao tenant ativo do token.
    statement = select(TenantUser).join(Tenant, TenantUser.tenant_id == Tenant.id).where(TenantUser.id == user_id, TenantUser.tenant_id == tenant_id, TenantUser.is_active.is_(True), Tenant.is_active.is_(True))  # Vincula a identidade autenticada à mesma organização.
    return session.scalar(statement)  # Devolve somente uma conta ativa no tenant declarado pelo token.


def create_tenant_user(session: Session, tenant_id: UUID, full_name: str, email: str, password_hash: str, role: str) -> TenantUser:  # Cria uma conta no tenant escolhido pelo administrador autenticado.
    user = TenantUser(tenant_id=tenant_id, full_name=full_name, email=email, password_hash=password_hash, role=role)  # Vincula a conta ao tenant sem aceitar outro tenant do cliente.
    session.add(user)  # Agenda a inserção da conta na transação atual.
    session.commit()  # Persiste a conta e suas restrições de unicidade.
    session.refresh(user)  # Carrega o identificador e a data criados pelo banco.
    return user  # Devolve o novo membro sem devolver sua senha em texto.
