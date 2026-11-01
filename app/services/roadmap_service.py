# Interpreta tarefas marcadas no roadmap e calcula percentuais de conclusão.

import re  # Identifica títulos de fase e caixas de seleção no Markdown.
from typing import Any  # Tipifica os dados estruturados devolvidos pela API.


def build_roadmap_progress(markdown: str, source_name: str) -> dict[str, Any]:  # Calcula progresso usando tarefas explícitas do arquivo.
    phases: list[dict[str, Any]] = []  # Acumula fases e tarefas sem armazenar progresso duplicado.
    current_phase: dict[str, Any] | None = None  # Mantém a fase à qual novas tarefas pertencem.
    for line in markdown.splitlines():  # Interpreta o arquivo atualizado linha por linha.
        heading = re.match(r"^##\s+(.*)", line.strip())  # Reconhece somente cabeçalhos de segundo nível como fases.
        task = re.match(r"^\s*-\s+\[([ xX])\]\s+(.*)", line)  # Reconhece tarefas concluídas ou pendentes.
        if heading:  # Inicia uma fase quando encontra um cabeçalho.
            current_phase = {"name": heading.group(1).strip(), "tasks": []}  # Cria a fase e a lista local de tarefas.
            phases.append(current_phase)  # Preserva a ordem original das fases.
        elif task:  # Adiciona uma tarefa quando a linha contém uma caixa marcada.
            if current_phase is None:  # Cria uma fase padrão se houver tarefa antes do primeiro cabeçalho.
                current_phase = {"name": "Geral", "tasks": []}  # Agrupa tarefas sem fase declarada.
                phases.append(current_phase)  # Inclui a fase padrão na resposta.
            current_phase["tasks"].append({"title": task.group(2).strip(), "completed": task.group(1).lower() == "x"})  # Registra título e estado da tarefa.
    tasks = [task for phase in phases for task in phase["tasks"]]  # Reúne tarefas para obter o progresso total.
    total_tasks = len(tasks)  # Conta tarefas marcadas no documento.
    completed_tasks = sum(task["completed"] for task in tasks)  # Conta tarefas que foram marcadas como concluídas.
    for phase in phases:  # Calcula também o progresso específico de cada fase.
        phase_tasks = phase["tasks"]  # Reutiliza a lista já agrupada para a fase.
        phase_total = len(phase_tasks)  # Conta tarefas incluídas naquela fase.
        phase_completed = sum(task["completed"] for task in phase_tasks)  # Conta tarefas concluídas naquela fase.
        phase["completed_tasks"] = phase_completed  # Expõe a quantidade concluída da fase.
        phase["total_tasks"] = phase_total  # Expõe a quantidade total de tarefas da fase.
        phase["completion_percent"] = round(phase_completed / phase_total * 100, 2) if phase_total else 0.0  # Evita divisão por zero em fases sem tarefas.
    return {  # Entrega contagens e percentuais derivados do próprio roadmap.
        "source": source_name,  # Informa qual arquivo foi usado como fonte.
        "completed_tasks": completed_tasks,  # Expõe o número global de tarefas concluídas.
        "total_tasks": total_tasks,  # Expõe o número global de tarefas rastreadas.
        "completion_percent": round(completed_tasks / total_tasks * 100, 2) if total_tasks else 0.0,  # Calcula o percentual global sem inventar progresso.
        "phases": phases,  # Expõe cada fase, suas tarefas e seu percentual.
    }  # Finaliza o objeto de progresso.
