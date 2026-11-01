# Pesquisa e validação — Fase 1

## Objetivo

Investigar como agricultores, agrônomos e operadores de colheitadeiras medem e
interpretam perdas de grãos após a colheita mecanizada. As entrevistas devem
ajudar a priorizar problemas, validar o fluxo do produto e identificar quais
decisões exigem orientação agronômica ou testes de campo.

Este roteiro é um instrumento de pesquisa, não evidência de que entrevistas ou
validações já ocorreram. Não apresentar estimativas da plataforma como
resultados comprovados.

## Hipóteses preliminares a investigar

As notas existentes em `design thinking.txt` apontam os temas abaixo. São
indícios para orientar a pesquisa, não resultados confirmados com usuários:

| Hipótese | Indício nas notas do projeto | Como investigar |
| --- | --- | --- |
| A medição pode variar bastante conforme o ponto amostrado. | As notas perguntam se várias fotos de pontos diferentes poderiam ser agregadas e observam que o ponto fotografado pode alterar o resultado. | Pedir que cada perfil descreva como escolhe pontos, como lida com variação e que desenho de amostragem considera representativo. |
| É difícil distinguir grãos de resíduos e elementos do solo. | As notas perguntam como a IA diferenciaria grãos de resíduos vegetais. | Levantar quais materiais aparecem no campo, em quais condições a distinção falha e como uma pessoa faz a classificação. |
| Uma contagem manual é necessária como referência. | As notas propõem comparar a contagem da IA com a contagem manual. | Perguntar quem faria a medição de referência, com qual método e como registrar divergências e incerteza. |
| Contagem isolada pode não comunicar o impacto da perda. | As notas sugerem apresentar peso e valor financeiro, além de grãos. | Investigar quais unidades apoiam decisões e quais dados e fatores seriam necessários para cada conversão. |
| Comparações e histórico podem apoiar decisões operacionais. | As notas citam comparar talhões, regulagens de colheitadeira e acompanhar a evolução. | Perguntar quais variáveis devem ser registradas para que as comparações sejam justas e úteis. |
| Um fluxo simples de captura pode facilitar o uso. | As notas mencionam o fluxo de tirar foto, informar área e receber resultado. | Observar como as pessoas fariam a tarefa no campo e identificar etapas, restrições e informações indispensáveis. |
| A solução precisa ser avaliada em condições reais antes de inspirar confiança. | As considerações pedem testes em áreas reais e comparação com métodos tradicionais. | Com agrônomos, definir protocolo de campo, condições de teste e critérios de aceitação antes de qualquer alegação de precisão. |

Essa síntese ajuda a priorizar entrevistas, mas não comprova frequência,
gravidade ou prioridade dos problemas. Registrar evidência por perfil e procurar
casos divergentes antes de promover qualquer hipótese a requisito.

## Preparação e registro

- Buscar participantes com experiência recente na cultura e operação discutidas.
- Explicar o objetivo da conversa e pedir autorização antes de registrar notas
  ou gravações.
- Evitar coletar nomes, contatos ou dados da propriedade que não sejam
  necessários. Se forem necessários para acompanhamento, pedir consentimento e
  armazená-los separadamente das respostas.
- Registrar cada entrevista com um código, por exemplo `AG-01` (agricultor),
  `AGR-01` (agrônomo) ou `OP-01` (operador).
- Registrar data, perfil, região de forma ampla, culturas e experiência
  relevante. Identificar separadamente fatos observados, opiniões, hipóteses e
  decisões.
- Não sugerir respostas nem tratar soja, milho, sacas, número de amostras ou
  método de cálculo como escolhas já aprovadas.

## Abertura sugerida

> Estamos pesquisando como identificar e medir grãos que ficam no solo após a
> colheita mecanizada. Ainda não estamos validando um produto pronto. Queremos
> entender sua prática atual, dificuldades e o que tornaria uma medição útil.
> Não há respostas certas ou erradas. Você autoriza o registro de anotações?

## Perguntas comuns

1. Qual é sua função e que atividades relacionadas à colheita ou avaliação de
   perdas você realiza?
2. Em quais culturas e condições de operação tem experiência? Há quanto tempo?
3. Conte sobre a última vez em que foi necessário avaliar perdas após a
   colheita. O que aconteceu, passo a passo?
4. Como a perda foi medida ou estimada? Que ferramentas, unidades e referências
   foram usadas?
5. O que torna essa medição difícil, demorada ou pouco confiável?
6. Como se escolhem os pontos ou áreas avaliados? O resultado muda entre pontos
   ou condições? Como isso é tratado hoje?
7. Como se distingue o grão perdido de palha, vagens, torrões ou outros
   elementos presentes no solo?
8. Como o resultado é usado para tomar uma decisão? Quem precisa entendê-lo?
9. Que informação seria mais útil: contagem, massa, perda por área, valor
   financeiro, comparação ou outra? Por quê?
10. Quais erros ou incertezas seriam inaceitáveis? Como deveriam ser
    comunicados?
11. Que fatores do campo dificultariam usar uma câmera ou enviar imagens, como
    iluminação, poeira, conectividade, tempo ou equipamento?
12. O que ainda não perguntamos e que seria importante para medir ou reduzir
    perdas?

## Perguntas por perfil

### Agricultores

- Como você decide se a perda observada exige alguma ação?
- Quais comparações seriam úteis: entre talhões, datas, máquinas ou regulagens?
- Que resultado e explicação seriam claros o bastante para apoiar uma decisão?
- Você teria interesse em acompanhar um histórico? Quais informações deveriam
  ou não deveriam ser guardadas?

### Agrônomos

- Qual método de referência recomenda para medir perdas na cultura mencionada?
- Como devem ser delimitadas e distribuídas as áreas de amostragem?
- Quantas amostras ou repetições seriam necessárias e em quais condições?
- Qual unidade e cálculo são apropriados para expressar perda por área?
- Quais fatores agronômicos afetam conversões para massa, sacas ou valor?
- Como desenhar uma comparação justa com contagem manual e avaliar a incerteza?

### Operadores de colheitadeiras

- Em que momento e local a avaliação de perdas é feita durante a operação?
- Quais regulagens e condições de máquina/campo precisam ser registradas para
  interpretar uma medição?
- Que mudanças de regulagem são viáveis durante a operação e como se verifica
  seu efeito?
- Quais obstáculos práticos impediriam capturar imagens ou registrar
  informações no campo?

## Validação do conceito e dos requisitos

Depois de ouvir a prática atual, apresentar o conceito de forma neutra:

> Uma ferramenta poderia registrar imagens de áreas amostradas e apresentar
> uma estimativa, acompanhada de informações sobre a amostra e a incerteza.
> Dependendo da metodologia validada, também poderia resumir várias amostras.

Perguntar:

- O que nesse fluxo ajudaria ou não ajudaria? O que está faltando?
- Que etapas ou informações deveriam ser obrigatórias antes de apresentar um
  resultado?
- Que comparação com uma medição manual daria confiança suficiente para testar
  o conceito?
- Que condições fariam você não confiar ou não usar o resultado?
- Que nível de conectividade e tempo de espera é realista no contexto de uso?
- Há preocupação com armazenamento ou compartilhamento de imagens e dados da
  propriedade?

Não prometer precisão, reconhecimento de cultura, funcionamento offline ou
conversões financeiras antes de validação e implementação.

## Ficha para cada entrevista

| Campo | Registro |
| --- | --- |
| Código da entrevista | |
| Data | |
| Perfil (agricultor, agrônomo ou operador) | |
| Região ampla | |
| Culturas e experiência relevantes | |
| Consentimento para anotações/gravação | |
| Método atual de medição | |
| Dificuldades citadas (nas palavras do participante) | |
| Unidades e ferramentas usadas | |
| Necessidades e decisões apoiadas | |
| Condições que afetam a coleta | |
| Critérios de confiança/aceitação | |
| Citações autorizadas e anonimizadas | |
| Fatos observados | |
| Opiniões ou hipóteses | |
| Perguntas em aberto / acompanhamento | |

## Síntese entre entrevistas

Após as conversas, agrupar evidências por perfil e cultura sem transformar uma
opinião isolada em requisito. Para cada tema, registrar:

| Tema | Evidência e códigos das entrevistas | Perfis/culturas observados | Convergências e divergências | Próxima validação |
| --- | --- | --- | --- | --- |
| Problema prioritário | | | | |
| Método atual | | | | |
| Cultura inicial | | | | |
| Amostragem e área de referência | | | | |
| Unidade e cálculo | | | | |
| Comparação manual | | | | |
| Uso e interpretação do resultado | | | | |
| Restrições de campo | | | | |
| Privacidade e conectividade | | | | |

## Critérios para encerrar a pesquisa da Fase 1

Não encerrar a fase apenas por concluir este roteiro. Reunir evidências de que:

- os três perfis previstos foram ouvidos, ou a ausência de algum perfil e seus
  impactos foram justificados;
- o problema prioritário e a cultura inicial foram escolhidos com justificativa;
- a metodologia de coleta e medição foi revisada por profissional agronômico
  qualificado;
- os requisitos funcionais e não funcionais foram atualizados com critérios
  observáveis e unidades explícitas;
- as incertezas, limitações e decisões pendentes foram registradas;
- o roadmap foi atualizado somente para atividades realmente concluídas.
