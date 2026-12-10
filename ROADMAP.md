# Roadmap do MOQPA

Este arquivo é a fonte única do planejamento. A API lê este Markdown a cada
consulta e calcula o percentual a partir das tarefas `[x]` concluídas; tarefas
sem marcação `[ ]` continuam pendentes. O percentual geral conta cada tarefa
igualmente e as fases também exibem seu próprio percentual.

## Fase 1 — Pesquisa e validação
- [ ] Entrevistar agricultores, agrônomos e operadores de colheitadeiras.
- [ ] Identificar as principais dificuldades na medição das perdas.
- [ ] Escolher e validar a cultura inicial, como soja ou milho.
- [ ] Validar e revisar os requisitos funcionais e não funcionais.
- [ ] Registrar a metodologia agronômica de coleta e medição.

## Fase 2 — Coleta e preparação dos dados
- [ ] Fotografar grãos perdidos em áreas de referência delimitadas.
- [ ] Criar um conjunto de imagens com condições variadas de solo e iluminação.
- [ ] Anotar as imagens com caixas de detecção e classes revisadas.
- [ ] Organizar versões, origem, cultura e licença do conjunto de dados.
- [ ] Definir um protocolo reproduzível para coleta no campo.

## Fase 3 — Inteligência artificial e estimativas
- [ ] Treinar ou ajustar um modelo para detectar os grãos definidos no escopo.
- [ ] Avaliar o modelo em imagens que não participaram do treinamento.
- [ ] Medir precisão, revocação e erro de contagem contra validação manual.
- [ ] Implementar cálculos agronômicos de perdas com unidades e parâmetros explícitos.
- [ ] Validar estimativas de peso e valor financeiro com orientação agronômica.
- [x] Implementar classificador k-NN supervisionado por amostras na imagem.
- [x] Integrar uma rota de inferência YOLO à API sem bloquear o event loop.

## Fase 4 — Plataforma e dados espaciais
- [x] Criar a base modular MVC com FastAPI e separar controllers, serviços e modelos.
- [x] Disponibilizar uma rota que lê o arquivo Requisitos.md diretamente da raiz.
- [x] Calcular o avanço geral e por fase a partir das tarefas deste roadmap.
- [x] Configurar API e PostgreSQL/PostGIS como serviços do Docker Compose.
- [x] Criar organizações e contas de usuário associadas a um tenant.
- [x] Implementar login por organização, hashing Argon2 e autenticação JWT.
- [x] Filtrar gravações e consultas de propriedades pelo tenant autenticado.
- [x] Permitir que administradores criem membros somente na própria organização.
- [x] Versionar o schema multi-tenant inicial e interromper migração legada insegura.
- [ ] Preparar PostgreSQL com PostGIS e validar a inicialização do schema espacial.
- [ ] Persistir propriedades com polígonos GeoJSON e calcular áreas em hectares.
- [ ] Validar isolamento de tenants com dois bancos/organizações em ambiente Docker.
- [ ] Implementar análises de imagem, resultados e histórico por talhão.
- [ ] Permitir envio de fotografias e devolver resultados e métricas de confiança.
- [ ] Calcular perdas em kg/ha, sacas/ha e reais com parâmetros configuráveis.
- [x] Criar uma interface móvel para câmera, captura, revisão e envio de imagens.
- [ ] Criar relatórios para comparar talhões e acompanhar a evolução das perdas.
- [ ] Versionar alterações do banco com migrações para ambientes de produção.
- [ ] Validar rotas, regras de domínio e persistência com testes automatizados.

## Fase 5 — Testes reais no campo
- [ ] Realizar testes em propriedades rurais parceiras.
- [ ] Comparar resultados da plataforma com contagens manuais padronizadas.
- [ ] Validar estimativas com profissionais da área agronômica.
- [ ] Coletar feedback dos agricultores e operadores.
- [ ] Corrigir falhas e melhorar a precisão a partir das medições de campo.
- [ ] Publicar uma versão piloto com critérios de aceitação documentados.

## Fase 6 — Lançamento e evolução
- [ ] Definir o modelo comercial e a cobrança por plano ou análise.
- [ ] Preparar materiais de apresentação para produtores e cooperativas.
- [ ] Conquistar clientes-piloto e estabelecer parcerias técnicas.
- [ ] Planejar a expansão para outras culturas com dados validados.
- [ ] Avaliar análises adicionais de consumo de água e perdas financeiras.