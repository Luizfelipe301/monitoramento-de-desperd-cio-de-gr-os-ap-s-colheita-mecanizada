# Lê os documentos de referência diretamente da raiz do projeto.

from pathlib import Path  # Permite verificar e ler arquivos sem cache em memória.

from app.core.config import PROJECT_ROOT, REQUIREMENTS_FILE, ROADMAP_FILE  # Reutiliza os caminhos configurados.


def _resolve_document(configured_name: str) -> Path:  # Localiza o documento configurado sem presumir a capitalização.
    configured_path = Path(configured_name)  # Converte a configuração em um caminho tipado.
    if configured_path.is_absolute():  # Aceita um caminho absoluto informado pelo ambiente.
        return configured_path  # Retorna o caminho absoluto sem alterá-lo.
    direct_path = PROJECT_ROOT / configured_path  # Procura primeiro o nome exato na raiz do projeto.
    if configured_path.parent == Path("."):  # Aplica a busca flexível de capitalização somente a nomes na raiz.
        for candidate in PROJECT_ROOT.iterdir():  # Permite diferenças de maiúsculas/minúsculas entre sistemas operacionais.
            if candidate.is_file() and candidate.name.casefold() == configured_path.name.casefold():  # Compara nomes ignorando capitalização.
                return candidate  # Retorna o arquivo com a capitalização real do sistema de arquivos.
    if direct_path.is_file():  # Reutiliza o caminho direto quando ele existe.
        return direct_path  # Retorna o arquivo localizado na raiz.
    raise FileNotFoundError(f"Documento não encontrado na raiz do projeto: {configured_path.name}")  # Informa a ausência sem retornar conteúdo falso.


def read_requirements() -> tuple[str, str]:  # Lê a versão atual dos requisitos em cada chamada da API.
    document_path = _resolve_document(REQUIREMENTS_FILE)  # Localiza o arquivo raiz configurado.
    return document_path.read_text(encoding="utf-8"), document_path.name  # Devolve texto atual e nome real do arquivo.


def read_roadmap() -> tuple[str, str]:  # Lê a versão atual do roadmap para calcular seu progresso.
    document_path = _resolve_document(ROADMAP_FILE)  # Localiza o arquivo raiz configurado.
    return document_path.read_text(encoding="utf-8"), document_path.name  # Devolve texto atual e nome real do arquivo.
