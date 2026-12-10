# Verifica a leitura dinâmica dos documentos e o cálculo de progresso.

from pathlib import Path  # Permite substituir caminhos de documento durante os testes.

import pytest  # Fornece fixtures e verificações para os casos de teste.
from fastapi.testclient import TestClient  # Exercita as rotas sem iniciar um servidor de rede.

from app.main import app  # Importa a aplicação montada para verificar suas rotas públicas.
from app.services import document_service  # Permite configurar a raiz de documentos de teste.
from app.services.roadmap_service import build_roadmap_progress  # Testa o cálculo sem acessar o banco.


def test_roadmap_progress_counts_completed_tasks_per_phase() -> None:  # Garante que os percentuais correspondem às tarefas marcadas.
    markdown = "## Fase A\n- [x] Entrega feita\n- [ ] Próxima entrega\n## Fase B\n- [X] Outra entrega\n"  # Define duas fases com estados mistos.
    progress = build_roadmap_progress(markdown, "ROADMAP.md")  # Calcula os dados usando o texto de teste.
    assert progress["completed_tasks"] == 2  # Confirma a contagem global concluída.
    assert progress["total_tasks"] == 3  # Confirma a contagem global de tarefas.
    assert progress["completion_percent"] == pytest.approx(66.67)  # Confirma o percentual total arredondado.
    assert len(progress["phases"]) == 2  # Confirma que o título principal não aparece como uma fase vazia.
    assert progress["phases"][0]["completion_percent"] == 50.0  # Confirma o percentual calculado na primeira fase.
    assert progress["phases"][1]["completion_percent"] == 100.0  # Confirma que a segunda fase está completa.


def test_requirements_are_read_again_for_each_call(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:  # Garante que a API não mantém cópia em cache.
    requirements_path = tmp_path / "Requisitos.md"  # Cria um arquivo isolado para o teste.
    requirements_path.write_text("Versão inicial", encoding="utf-8")  # Define o primeiro conteúdo do documento.
    monkeypatch.setattr(document_service, "PROJECT_ROOT", tmp_path)  # Redireciona a leitura para a pasta temporária.
    monkeypatch.setattr(document_service, "REQUIREMENTS_FILE", "requisitos.md")  # Verifica também a busca sem diferenciar maiúsculas.
    first_content, source_name = document_service.read_requirements()  # Lê a primeira versão do documento.
    requirements_path.write_text("Versão atualizada", encoding="utf-8")  # Altera o documento sem reiniciar o módulo.
    second_content, _ = document_service.read_requirements()  # Solicita o documento uma segunda vez.
    assert first_content == "Versão inicial"  # Confirma o conteúdo observado na primeira chamada.
    assert second_content == "Versão atualizada"  # Confirma que a chamada seguinte leu a alteração.
    assert source_name == "Requisitos.md"  # Confirma o nome real do arquivo localizado.


def test_system_routes_serve_live_documents_and_health() -> None:  # Garante que os endpoints iniciais estão conectados ao FastAPI.
    client = TestClient(app)  # Cria um cliente HTTP local sem depender do PostgreSQL.
    health_response = client.get("/api/v1/health")  # Consulta a verificação de disponibilidade do processo.
    requirements_response = client.get("/api/v1/requirements")  # Consulta os requisitos existentes na raiz.
    roadmap_response = client.get("/api/v1/roadmap")  # Consulta o progresso calculado do roadmap.
    assert health_response.status_code == 200  # Confirma que a rota de saúde responde com sucesso.
    assert requirements_response.json()["source"] == "Requisitos.md"  # Confirma a fonte dinâmica dos requisitos.
    assert roadmap_response.json()["total_tasks"] > 0  # Confirma que o roadmap contém tarefas rastreáveis.


def test_scanner_page_and_assets_are_served() -> None:
    client = TestClient(app)

    page_response = client.get("/")
    script_response = client.get("/static/scanner.js")
    style_response = client.get("/static/scanner.css")

    assert page_response.status_code == 200
    assert 'data-api-prefix="/api/v1"' in page_response.text
    assert "Aponte a câmera" in page_response.text
    assert script_response.status_code == 200
    assert "getUserMedia" in script_response.text
    assert style_response.status_code == 200
