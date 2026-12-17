# Sentinela: Detector de Incêndio em Ambientes Externos

> Nota: O conteúdo está parcialmente disponível. O documento está em processo de reescrita.

## O Problema

Segundo a Confederação da Agricultura e Pecuária do Brasil (CNA), entre os meses de junho e agosto de 2024 o setor do agronegócio sofreu um prejuízo econômico estimado em R$ 14,7 bilhões. Sendo a maior parte do prejuízo distribuída entre as categorias de pecuária, pastagem e plantações de cana-de-açúcar. Renata Libonati, doutora em geociências e coordenadora do Laboratório de Aplicações de Satélites Ambientais (Lasa) da Universidade Federal do Rio de Janeiro, afirma o seguinte: "De todos os incêndios que acontecem no Brasil, cerca de 1% é originado por raio. Todos os outros 99% são de ação humana". No agronegócio, em muitos subsetores, o fogo é utilizado como ferramenta de trabalho. Desempenhando papéis como a eliminação de biomassa seca e o de cana-de-açúcar em áreas onde a declividade do terreno inviabiliza a colheita mecanizada. Há regras rígidas para o uso do fogo como ferramenta. Estas regras, porém, por muitas vezes são negligenciadas.

O fogo depende de três fatores: Calor, combustível e comburente. Em áreas abertas no geral, o oxigênio (comburente) é uma das dependências que está presente. No agronegócio, o combustível está em absolutamente todos os lugares. Na agricultura, em plantações de soja, milho, cana-de-açúcar, café, algodão, etc. Na pecuária, especialmente em áreas de pastagem. E na silvicultura em fazendas de árvores, especialmente as que focam no cultivo de eucalipto e pínus por terem alta inflamabilidade e pela extensão em que são cultivadas no Brasil e no mundo. O terceiro pilar é o calor, que entra na conta principalmente por ação humana quando as normas de utilização do fogo são negligenciadas. E elas são, muito frequentemente. Em resumo: no agronegócio, tudo de que um incêndio precisa para iniciar e se espalhar existe em abundância.

Por vezes, é extremamente difícil evitar que um incêndio seja iniciado. Portanto, o que se pode fazer é assegurar que o fogo não se alastre indiscriminadamente. Para isso, é preciso primeiro saber que o incêndio existe o mais rápido possível.

## Soluções Existentes e Análise Comparativa

| Tecnologia                                    | Ambiente Ideal                             | Alcance                  | Latência de Detecção | Custo de Implantação              | Principais Limitações                                                                       |
| :-------------------------------------------- | :----------------------------------------- | :----------------------- | :---------------------- | :---------------------------------- | :-------------------------------------------------------------------------------------------- |
| **Detectores de Fumaça Convencionais** | Ambientes internos e fechados              | Alguns metros            | Segundos a minutos      | Cerca de R$ 50,00 por nó           | Depende que as partículas de fumaça alcancem o sensor                                       |
| **Câmeras Térmicas**                  | Áreas externas e industriais              | Dezenas de metros        | Quase instantâneo      | R$ 5.000,00 a R$ 7.000,00 por nó | Sensíveis a superfícies metálicas aquecidas pelo sol                                       |
| **Sensoriamento Remoto por Satélite**  | Monitoramento regional e continental       | Milhares de quilômetros | Horas a dias            | Baixo para o usuário final         | Detectam o incêndio apenas quando já alcançou proporções desastrosas                     |
| **Sentinela** (Visão Computacional)    | Áreas externas com linha de visão direta | Quilômetros             | Segundos a minutos      |                                     | Requer campo de visão desobstruído e a eficácia depende diretamente da qualidade da imagem |

Conforme o exposto, outras tecnologias para detecção de incêndio falham em diferentes fatores como o ambiente de aplicação, alcance de detecção, latência e custo. No Brasil, a empresa de referência em detecção de incêndio no setor do agronegócio é a **umgrauemeio**, que opera as detecções de forma remota, capturando as imagens de câmera por torres locais de observação. Quando o produtor está localizado dentro da área de cobertura das torres já existentes, há planos muito acessíveis que utilizam essa infraestrutura. Em propriedades fora dessa área, o custo se torna um pouco maior, exigindo a instalação de novas torres. Dessa forma, é preciso discernir as necessidades reais do cliente. Ponderando a relação custo-benefício, a infraestrutura da propriedade e a necessidade de atuação local e autônoma.

## O Que é o Sentinela e Como Funciona

O Sentinela é um sistema de monitoramento local autônomo e altamente eficiente em recursos computacionais. Um computador central consome as imagens das câmeras via protocolo RTSP (Real-Time Streaming Protocol), processa as imagens por uma rede neural com segmentação e realiza o pós-processamento aplicando diversas estratégias de validação das detecções identificadas pela rede neural. Conforme as detecções sejam validadas, pode realizar atuações no meio físico como a ativação de sirenes de emergência, desligamento de redes elétricas, ativação de mecanismos de controle de fogo, etc. O programa de monitoramento não depende de nenhum recurso computacional ou de rede externo.

## Demonstrações

### Processamento de Detecção Direta

O vídeo abaixo revela exatamente o que o programa de monitoramento "enxerga" durante o processamento dos resultados entregues pela rede neural na estratégia de detecção direta por chamas. No canto superior esquerdo é possível observar um texto indicativo quando o programa considera que o incêndio está ativo. O vídeo utilizado como base foi baixado do site [UltimateChase](http://ultimatechase.com/). Caso a plataforma não renderize o vídeo, por favor, clique em "Assistir ao vídeo".

<div align="center">
  <video src="assets/demonstracao_processamento_fogo.mp4" width="420px" controls></video>
  <p>
    <a href="assets/demonstracao_processamento_fogo.mp4"><strong>Assistir ao vídeo</strong></a>
  </p>
</div>

### Processamento de Detecção Indireta 

Já o vídeo abaixo revela o que o programa "enxerga" durante o processamento dos resultados pela estratégia de detecção indireta por fumaça. Novamente, no canto superior esquerdo, é possível observar um texto indicativo quando o programa considera que o incêndio está ativo. O vídeo utilizado é de autoria da [HPWREN](https://www.hpwren.ucsd.edu/) (High Performance Wireless Research and Education Network). Caso a plataforma não renderize o vídeo, por favor, clique em "Assistir ao vídeo".

<div align="center">
  <video src="assets/demonstracao_processamento_fumaca.mp4" width="420px" controls></video>
  <p>
    <a href="assets/demonstracao_processamento_fumaca.mp4"><strong>Assistir ao vídeo</strong></a>
  </p>
</div>

### Integração com Microcontroladores

Este vídeo demonstra o funcionamento do ciclo completo de detecção e atuação. O programa de monitoramento consome o vídeo em tempo real do ESP32 CAM via rede Wi-Fi, processa o vídeo e conforme as interpretações, envia uma requisição HTTP para o ESP32, que então comanda que o relé feche o circuito. Este vídeo foi gravado durante a noite. Por isso, a sirene permaneceu desligada. A ativação pode ser confirmada visualmente pelo LED do relé, que acende assim que o contato é fechado.

<div align="center">
  <video src="assets/demonstracao_microcontrolador.mp4" width="420px" controls></video>
  <p>
    <a href="assets/demonstracao_microcontrolador.mp4"><strong>Assistir ao vídeo</strong></a>
  </p>
</div>

## Treinamento da Rede Neural

O treinamento da rede neural foi realizado utilizando a técnica de transfer learning, que consiste em congelar partes estruturais de uma rede neural que já é capaz de identificar objetos de forma confiável e adaptar alguns de seus componentes para detectar, classificar e segmentar objetos que originalmente ela não foi treinada para lidar.

### Dados de Treinamento

As versões iniciais do modelo foram treinadas utilizando um conjunto de dados de detecção sem segmentação incluindo apenas duas classes: "Fogo" e "Fumaça". Posteriormente, houve a necessidade de utilizar máscaras de segmentação para poder determinar a área de cobertura dos objetos identificados em relação ao tamanho da imagem, novamente, incluindo apenas duas classes: "Fogo" e "Fumaça". Após uma série de testes grosseiros, percebeu-se que o modelo tinha uma tendência de confundir o sol com fogo e as nuvens com fumaça, o que é inadmissível em um dispositivo que irá operar exatamente em áreas externas em que esses objetos estarão visíveis constantemente. Por isso, novamente o conjunto de dados teve de evoluir. Para tanto, foram mesclados dois conjuntos de dados: um com as classes de "Fogo" e "Fumaça" e outro com as classes de "Sol" e "Nuvens". Assim, a rede neural seria capaz de distinguir explicitamente entre os objetos.

Na versão do modelo treinada com o conjunto de dados mesclado, foi identificado um descompasso das métricas de treinamento (eram muito mais altas que o esperado) em decorrência da formação dos conjuntos de dados que eram compostos por diversos frames de um mesmo vídeo. Às vezes os frames de um mesmo vídeo estavam no conjunto de treino, no conjunto de validação e no conjunto de teste, cada um contendo frames extremamente similares uns aos outros. Como consequência, durante o treinamento, o modelo apresentava uma perda por época menor do que deveria e dessa forma não aprendia da forma mais eficiente possível. Então, o conjunto de dados mesclado sofreu uma grande mudança. Foram segregados rigorosamente os frames originados de uma mesma fonte, garantindo que não haja frames do mesmo vídeo entre os conjuntos de treino, validação e teste. Além de descartar os frames extremamente similares para evitar que a rede neural aprendesse muitos detalhes sobre um domínio muito específico e para favorecer a generalização. Dessa forma, o modelo chegou à sua versão mais atual com métricas de treinamento mais realistas e com ótima capacidade de detecção dos objetos.

### Métricas de Treinamento

#### Matriz de Confusão Normalizada

Como pode ser observado abaixo, o modelo teve uma capacidade ótima de diferenciar todos os objetos existentes no conjunto de dados. Tendo confundido pouquíssimas vezes entre "Fogo" e "Sol" e entre "Fumaça" e "Nuvens". Exatamente como planejado ao retreinar o modelo.

Também é possível perceber que apesar de a matriz de confusão parecer ótima no geral, o modelo apresentou uma confusão notável entre o fundo da imagem e algumas classes, especialmente a classe "Nuvens" e as duas principais classes: "Fogo" e "Fumaça".

![Matriz de Confusão Normalizada](assets/confusion_matrix_normalized.png)

#### Progresso das Pontuações de Perda

Na imagem abaixo, podemos observar diversos gráficos que evidenciam como as pontuações de perda evoluíram com o passar das épocas de treinamento. É possível perceber que ao longo das épocas, as principais pontuações de perda caíram consistentemente, tanto na etapa de treinamento quanto na etapa de validação, evidenciando que a rede neural de fato aprendeu sinais valiosos e se tornou capaz de generalizar.

Também podemos perceber que os gráficos de precisão e recall estão em patamares ideais para um treinamento com dados reais e ruidosos. No entanto, a métrica mAP50-95 está numericamente abaixo da média considerada como ideal para produção. Porém, essa observação deve ser tomada com muito cuidado, considerando que duas das classes do conjunto de dados são notoriamente difíceis de detectar com muita confiança devido à sua natureza amorfa e semi-translúcida, muitas vezes sem contornos marcantes. São elas: "Fumaça" e "Nuvens".

![Pontuações de Perda](assets/results.png)

## Monitoramento em Tempo Real

### Processamento da Imagem com ONNX Runtime

A fim de poder processar os frames do vídeo de forma mais econômica em recursos computacionais, o modelo treinado foi exportado e utilizado no formato ONNX (Open Neural Network Exchange). A utilização do modelo por este método, no entanto, exige um pós-processamento de uma complexidade notável. Por isso, o programa de monitoramento encapsula toda a lógica do processamento dos frames na classe FrameProcessor, que recebe nada mais que a imagem a ser analisada e retorna uma lista de objetos com informações sobre todas as detecções que o modelo encontrou, devidamente filtradas pelo algoritmo NMS (Non-Maximum Suppression) que elimina detecções redundantes.

Abaixo, um diagrama que representa a estrutura e as relações entre as classes desta fase do monitoramento.

```mermaid
classDiagram

class FrameProcessor {
    +InferenceSession session
    +String session_out_name_0
    +String session_out_name_1
    +String session_in_name
    +int preprocess_image_size
    +float min_confidence
    +float min_nms_iou
    +List~String~ class_names
    +int num_classes
    +Callable[[Exception], None] on_exception

    +process_image(image: np.ndarray) List~Detection~
}

class Detection {
    +int id
    +String class_name
    +int class_index
    +float confidence
    +np.ndarray box
    +np.ndarray mask
    +float mask_coverage
}

FrameProcessor ..> Detection : Retorna
```

### Filtros Temporais

Ao trabalhar com vídeos, seria muito limitante não poder analisar informações de frames separados de forma conjunta. O mais ideal é de fato que haja alguma forma de considerar as informações temporalmente, garantindo que as decisões do programa sejam baseadas em sinais frequentes e consistentes, e não pontuais.

Neste projeto, uma das principais formas de fazer isso é utilizando os filtros temporais que se dividem em dois tipos. O primeiro é filtro temporal de presença que tem um objetivo muito simples: validar se nos últimos X frames o objeto alvo teve uma taxa de detecção mínima. O segundo tipo é o filtro temporal de regressão linear que valida o crescimento de um valor numérico ao longo de um período definido.

### Estratégias de Detecção

O programa de monitoramento conta com diferentes estratégias de detecção de incêndio completamente independentes. Um incêndio pode ser detectado tanto ao constatar de forma visualmente direta a presença de fogo descontrolado como ao identificar uma nuvem de fumaça que tenha comportamento compatível com fumaça de incêndio. Devido à complexidade e à enorme diferença entre essas estratégias, foi implementada uma arquitetura que permite que elas existam e operem de forma completamente desacoplada.

#### Detecção Direta por Chamas

Nesta estratégia, a cada frame é verificado se há um objeto identificado como fogo. Mas, não basta que o objeto tenha sido detectado, é ideal exigirmos que a rede neural tenha uma confiança mínima de que o objeto indicado é de fato o objeto alvo e está localizado corretamente. Por isso, a primeira de todas as verificações procura filtrar as detecções, descartando aquelas que não satisfazem um valor mínimo de confiança.

É natural que na visão computacional, as redes neurais algumas vezes detectem um determinado objeto onde ele não existe. Especialmente em caixas de detecção pequenas onde há pouca informação visual. Por isso, uma das primeiras etapas dessa estratégia de detecção é a validação da área de cobertura do objeto detectado, que é simplesmente um percentual que indica quanto do frame ele ocupa. Caso a área de cobertura seja menor do que um limite mínimo definido, então a detecção é descartada.

Em seguida, os filtros temporais registram se naquele frame houve alguma instância do objeto procurado que foi capaz de satisfazer todos os critérios anteriores. Conforme os filtros temporais vão ficando cheios, o programa começa a considerar seus resultados. Caso algum filtro temporal esteja cheio e indique que a taxa de presença foi maior que o mínimo configurado para aquele filtro específico, então o programa considera o incêndio como detectado.

Não é utilizado apenas um filtro temporal, e sim três. Os filtros temporais são dispostos em degraus, permitindo que incêndios mais agressivos sejam detectados mais rápido e que incêndios mais sutis também sejam detectados, apesar de demorar um pouco mais. 

| Tempo (s) | Presença Mínima |
| :-------- | :-------------- |
| 4         | 50.0%           |
| 16        | 25.0%           |
| 64        | 12.5%           |

Da forma que os degraus estão configurados, um incêndio pode ser detectado em 4 segundos caso satisfaça os critérios com muita frequência. Ou então em até 64 segundos conforme seja mais difícil de detectar. Estes parâmetros exigem adaptações com base em experimentos reais e devem ser ajustados conforme o ambiente em que o dispositivo seja utilizado.

#### Detecção Indireta por Fumaça

A segunda, mais complexa e mais lenta estratégia é a detecção indireta por fumaça. Essa estratégia consiste em analisar não apenas a presença da fumaça no vídeo, mas também o comportamento do objeto. Naturalmente, fumaça de incêndio tende a subir e a crescer em volume. Essas são duas coisas que a segmentação nos permite observar com mais precisão. A cada frame, as detecções de fumaça passam por um algoritmo próprio de rastreamento que atribui a elas um identificador único. Utilizando esse identificador único, os filtros temporais por regressão linear são capazes de separar a quais focos certas informações pertencem.

Além de monitorar o comportamento da fumaça, também foi permitido que as mudanças fossem detectadas em diferentes intensidades. Para isso, foram utilizados filtros temporais em degraus. Por exemplo, se a fumaça teve tendência de subir visualmente a uma taxa de X por frame nos últimos Y frames, o programa de monitoramento considera que há um incêndio detectado. Se a fumaça teve tendência de subir um pouco mais devagar, mas por mais tempo, então o programa de monitoramento também considera que há um incêndio. Isso permite três coisas: que incêndios que crescem mais rápido sejam detectados em menos tempo, que incêndios que crescem mais devagar sejam detectados e que incêndios mais distantes da câmera também sejam detectados.

##### Crescimento do Centróide

Para sabermos se o objeto tende a subir, a cada frame foram calculados os centróides verticais com base nas máscaras de segmentação. Dessa forma, não foi considerada unicamente a altura que a caixa de detecção alcança, mas também a distribuição visual da massa de fumaça. Se a massa se concentra na parte superior da caixa, o centróide tende a ser mais alto. Se a massa se concentra na parte inferior da caixa, o centróide tende a ser mais baixo.

Naturalmente, o centróide pode variar de mais baixo para mais alto conforme o tamanho do frame for maior ou menor em altura. Por isso, o centróide é normalizado antes de todos os cálculos dos filtros temporais.

Os filtros temporais referentes ao crescimento do centróide nesse momento estão configurados da seguinte maneira.

| Modo de Cálculo  | Tempo (s) | Crescimento |
| :--------------- | :-------- | :---------- |
| Absoluto         | 16        | 0.12500     |
| Absoluto         | 64        | 0.06250     |
| Absoluto         | 256       | 0.03125     |

O modo de cálculo dos filtros temporais define a forma como a métrica alvo é calculada. Para cálculo absoluto, o crescimento é calculado em um número contínuo. Já para o cálculo relativo, o crescimento é calculado com base em um valor inicial.

De tal maneira, o programa de monitoramento considera um foco de fumaça como originado por um incêndio em três casos: se em 16 segundos o centróide aumentar em 12.5%, se em 64 segundos o centróide aumentar em 6.25% ou se em 256 segundos o centróide aumentar em 3.125%. Estes parâmetros exigem adaptações com base em experimentos reais e devem ser ajustados conforme o ambiente em que o dispositivo seja utilizado.

###### Demonstração Visual do Cálculo de Centróide da Fumaça

Abaixo, é possível observar o centróide de massa vertical que é representado pela linha horizontal azul. Note que a máscara de segmentação da fumaça indica claramente uma maior concentração na parte superior da caixa de detecção. Por isso, o centróide vertical, que é calculado com base nessa máscara, também está visivelmente acima do centro vertical da caixa.

![Centróide da Fumaça](assets/centroide_massa_fumaca.png)

###### Gráfico de Ritmos de Crescimento do Centróide

![Ritmos de Crescimento do Centróide](assets/crescimento_centroide.png)
_Gerado por IA_

##### Crescimento da Área de Cobertura

A segunda informação utilizada foi a área de cobertura do objeto, que calcula o quanto do frame é ocupado pela máscara de segmentação identificada. O método de cálculo dos filtros temporais para essa métrica é relativo. Ou seja, calcula o crescimento com base em um valor inicial, e não em um valor proporcional ao tamanho do frame. Os filtros temporais referentes ao crescimento da área de cobertura nesse momento estão configurados da seguinte maneira.

| Modo de Cálculo | Tempo (s) | Crescimento |
| :--------------- | :-------- | :---------- |
| Relativo         | 16        | 1.00        |
| Relativo         | 64        | 0.50        |
| Relativo         | 256       | 0.25        |

Dessa forma, o programa de monitoramento considera um foco de fumaça como originado por um incêndio em três casos: se em 16 segundos a área de cobertura aumentar em 100%, se em 64 segundos a área de cobertura aumentar em 50% ou se em 256 segundos a área de cobertura aumentar em 25%. Novamente, esses parâmetros devem ser ajustados conforme o ambiente em que o dispositivo seja utilizado.

###### Demonstração Visual do Cálculo de Área de Cobertura da Fumaça

Nesta imagem, pode-se ver a máscara de segmentação da fumaça colorida de verde claro. A máscara de segmentação nos permite saber exatamente quantos pixels fazem parte do objeto detectado. Com base nisso, foi calculado o percentual da área de cobertura do objeto, dividindo a quantidade de pixels do objeto detectado pelo total de pixels no frame de acordo com suas dimensões.

![Área de Cobertura da Fumaça](assets/area_de_cobertura_fumaca.png)

###### Gráfico de Ritmos de Crescimento da Área de Cobertura

![Ritmos de Crescimento da Área de Cobertura](assets/crescimento_cobertura.png)
_Gerado por IA_

##### Algoritmo de Rastreamento Próprio (IoS Tracker)

Ao longo dos experimentos, foi observado um problema notável. Por muitas vezes, um incêndio não era detectado pela estratégia de detecção por fumaça por um motivo: o Byte Tracker clássico baseado em IoU (Intersection over Union) perdia com muita facilidade os identificadores dos objetos, quebrando as sequências de informações temporais.

O Byte Tracker clássico é ótimo para a maioria dos casos. Mas, para o contexto deste projeto, infelizmente não apresentou resultados suficientemente confiáveis. Por isso, foi escrito um algoritmo de rastreamento próprio baseado em IoS (Intersection over Smaller), que dimensiona a métrica de resultado proporcionalmente ao tamanho da menor caixa de detecção.

A cada frame, o rastreador recebe as novas detecções e compara com as detecções de referência dos rastreamentos ativos. Então, as caixas são comparadas entre si para atribuir às detecções seus identificadores adequados com base no estado do rastreador. Essa comparação ocorre da seguinte maneira: Primeiro, é verificado se o IoS entre as caixas a serem comparadas supera um valor mínimo desejado. Em seguida, é calculada a razão entre a área da caixa menor pela área da caixa maior. Se a razão também superar um valor mínimo desejado, então a caixa é considerada como adequada. Caso haja mais de uma caixa adequada para o mesmo rastreamento, o critério de desempate é a pontuação de compatibilidade, que nada mais é que a multiplicação entre o IoS e a razão entre as áreas das caixas. A detecção cuja caixa é a que apresentou maior pontuação de compatibilidade receberá o identificador e será definida como a nova caixa de referência. Cada rastreamento tem um tempo de vida (Time to Live) que é reiniciado assim que o algoritmo identificar uma caixa adequada ou decrementado quando o algoritmo não encontra uma caixa adequada nas detecções de um frame. Se o TTL chegar a zero, o rastreamento será descartado.

Dessa maneira, é exigida uma similaridade tanto em localização como em tamanho das caixas. Quando o algoritmo não encontra nenhuma caixa adequada para determinado rastreamento, o algoritmo simplesmente espera por novas detecções.

Agora, vamos falar dos resultados. Mesmo utilizando parâmetros muito generalistas para o IoS e razão mínima de proporcionalidade das caixas, em um determinado vídeo de experimento, o Byte Tracker identificou o mesmo incêndio com 11 identificadores diferentes ao longo do vídeo, tendo detectado o incêndio 5 minutos após os primeiros sinais de fumaça. Já o IoS Tracker identificou o mesmo incêndio com 4 identificadores diferentes ao longo do vídeo, tendo detectado o incêndio 3 minutos após os primeiros sinais de fumaça. Ambos os resultados poderiam ser otimizados aplicando um algoritmo NMS (Non-Maximum Suppression) mais rigoroso, evitando que o mesmo objeto seja detectado por duas caixas diferentes, mesmo que quase sem interseção alguma.

### Gravação de Incidentes

Em determinadas aplicações, pode ser relevante saber como o incêndio começou e como progrediu. Para suprir essa eventual necessidade, o sistema permite a gravação de incidentes. Assim que o programa de monitoramento considera o incêndio detectado, a gravação é iniciada salvando os frames consumidos até que o incêndio seja considerado não detectado. Muitos dos filtros temporais em ambas as estratégias de detecção demoram um certo tempo para validarem a ocorrência. Para disponibilizar mais informações visuais do incidente, também foi implementado um mecanismo de pré-gravação que mantém um certo número de frames anteriores ao momento da detecção, adicionando-os ao arquivo de vídeo de incidente.

### Registros de Logs

Além de registrar os incidentes, também é de suma importância registrar os logs de execução do programa de monitoramento a fim de facilitar eventuais diagnósticos de funcionamento. Para isso, foi implementado um mecanismo que registra os logs de execução do programa de monitoramento em arquivos de texto ordenados pela data e horário do registro.

### Tratamento de Exceções

Nesse sistema, é indispensável um tratamento de exceções inteligente, capaz de manter o monitoramento de pé conforme o possível. De longe, as exceções mais frequentes são relacionadas à conexão com as câmeras. Quando o programa de monitoramento passa muito tempo sem receber um novo frame, uma exceção é lançada e naturalmente o programa é interrompido. Assim que isso acontece, a lógica de persistência entra em ação, validando o número de retentativas de execução. Enquanto o número de retentativas não exceder o número máximo configurado, o programa simplesmente continuará reiniciando repetidamente até que a conexão com a câmera seja restabelecida. Dessa forma, só é necessário intervir quando o problema for persistente ou de fato necessite de uma intervenção.

## Sistema de Controle

Até o momento, muito se falou sobre o programa de monitoramento, o quê ele faz e como ele funciona. Mas, ele na realidade é apenas uma peça de todo o sistema. O sistema completo é na verdade composto por três principais componentes: o programa de monitoramento propriamente dito, a API que controla o monitoramento e a interface visual que consome a API e é integrante dela.

A API, desenvolvida utilizando FastAPI e SQLAlchemy permite a configuração de várias sessões de monitoramento com diferentes parâmetros, fontes de vídeo, mecanismos de ativação, lógicas de detecção, etc. Abaixo, as principais funcionalidades da API:

- CRUD de sessões de monitoramento
- Controle de execução de sessões de monitoramento
- Consulta de logs de execução por sessão
- Consulta de vídeos de incidentes por sessão
- Disponibilização de vídeo processado em tempo real por sessão
- Início automático de sessões de monitoramento
- Documentação no endpoint `/docs`

A fim de tornar o sistema portável e de fácil manutenção, foi utilizado o Docker para containerizá-lo. Idealmente a máquina dedicada para a execução dos containers do Sentinela deve estar com a função "Restore on AC Power Loss" ou equivalente ativada para que em uma eventual queda de energia a máquina seja ligada automaticamente e dessa forma o container do sistema de controle e as sessões de monitoramento voltem a funcionar sem necessidade de intervenção.

**Imagem da Documentação da API**

![Imagem da Documentação da API](assets/api_documentacao.png)

### Segurança

Essa API será disponibilizada em rede local para que outros dispositivos possam interagir com o sistema. Por isso, foi necessário implementar Basic Authentication, exigindo login e senha pré-definidos para que terceiros conectados à rede local não tenham acesso ao sistema. Apesar de utilizar Basic Authentication, o sistema ainda não se torna suficientemente seguro na rede local sem utilizar um certificado SSL para garantir o fluxo de dados criptografados entre os dispositivos com acesso e o sistema, impossibilitando a leitura das credenciais de autenticação durante o tráfego de dados. 

### Interface Visual

A interface visual é de uma composição muito simples devido à natureza de disponibilidade local, sendo desenvolvida com HTML, CSS e JS simples por um agente de IA, sempre de acordo com os requisitos funcionais. A fim de manter todo o sistema funcionando como um único corpo, a interface visual se tornou parte integrante da API, sendo servida como recurso estático no endpoint `/ui`.

**Imagem da Aba de Monitoramento ao Vivo**

![Imagem da Aba de Monitoramento ao Vivo](assets/interface_monitoramento_ao_vivo.png)

**Imagem da Aba de Sessões de Monitoramento**

![Imagem da Aba de Sessões de Monitoramento](assets/interface_sessoes_monitoramento.png)

**Imagem do Formulário de Cadastro e Atualização de Sessões**

![Imagem do Formulário de Cadastro e Atualização de Sessões](assets/interface_formulario_cadastro_edicao_sessao.png)

**Imagem da Aba de Consulta de Incidentes**

![Imagem da Aba de Consulta de Incidentes](assets/interface_consulta_incidentes.png)

**Imagem da Aba de Consulta de Logs de Execução**

![Imagem da Aba de Consulta de Logs de Execução](assets/interface_consulta_logs.png)

## Integração com Microcontroladores

## Custos

## Como Executar

## Referências

- [Incêndios causam prejuízos de mais de R$ 14 bilhões no campo](https://g1.globo.com/economia/agronegocios/noticia/2024/09/26/incendios-causam-prejuizos-de-mais-de-r-14-bilhoes-no-campo.ghtml)

### Dados

- [Fire and Smoke Segmentation Dataset — Roboflow Universe (`khoi-v0jxf`)](https://universe.roboflow.com/khoi-v0jxf/fire-smoke-segmentation-3ym8x)
- [Sol e Nuvens Dataset — Roboflow Universe (`ncolas-jordani`)](https://universe.roboflow.com/ncolas-jordani/testeeeee-icsnl)
- [Ultimate Chase — Stock Footage and Storm Video Production Services](http://ultimatechase.com/)
- [HPWREN — High Performance Wireless Research and Education Network](https://www.hpwren.ucsd.edu/)
