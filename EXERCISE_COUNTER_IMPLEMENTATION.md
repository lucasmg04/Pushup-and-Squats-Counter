# Documentacao Completa: Contador de Flexoes e Agachamentos com Pose Estimation

Este documento descreve em profundidade como o app **GET FIT** implementa a contagem automatica de flexoes (pushups) e agachamentos (squats) usando deteccao de pose corporal via camera em tempo real. O objetivo e que outra IA ou desenvolvedor consiga reproduzir esta implementacao em outro app com proposito similar.

---

## Indice

1. [Visao Geral da Arquitetura](#1-visao-geral-da-arquitetura)
2. [Stack Tecnologico](#2-stack-tecnologico)
3. [Pipeline Completo de Deteccao](#3-pipeline-completo-de-deteccao)
4. [Deteccao de Pose (MLKit)](#4-deteccao-de-pose-mlkit)
5. [Normalizacao e Embedding da Pose](#5-normalizacao-e-embedding-da-pose)
6. [Classificacao K-NN](#6-classificacao-k-nn)
7. [Suavizacao Temporal (EMA Smoothing)](#7-suavizacao-temporal-ema-smoothing)
8. [Contagem de Repeticoes](#8-contagem-de-repeticoes)
9. [Dados de Treinamento (CSV)](#9-dados-de-treinamento-csv)
10. [Integracao Camera → Classificacao → UI](#10-integracao-camera--classificacao--ui)
11. [Feedback por Voz (Text-to-Speech)](#11-feedback-por-voz-text-to-speech)
12. [Persistencia de Dados](#12-persistencia-de-dados)
13. [Codigo Completo de Cada Componente](#13-codigo-completo-de-cada-componente)
14. [Como Replicar em Outro App](#14-como-replicar-em-outro-app)

---

## 1. Visao Geral da Arquitetura

O app usa uma abordagem **sem calculo de angulos**. Em vez de calcular angulos entre articulacoes (ex: angulo do cotovelo), ele usa um classificador **K-Nearest Neighbors (K-NN)** que compara a pose atual com ~812 poses de treinamento pre-cadastradas em um arquivo CSV. A contagem de repeticoes e feita por uma maquina de estados simples com histerese.

```
Camera Frame (CameraX)
    |
    v
Google MLKit Pose Detection (33 landmarks 3D)
    |
    v
Normalizacao: Centraliza nos quadris, escala pelo tamanho do torso
    |
    v
Embedding: 23 distancias entre pares de articulacoes (vetores 3D)
    |
    v
Classificador K-NN: Compara com 812 amostras de treinamento
    |
    v
Resultado: "pushups_down", "pushups_up", "squats_down", "squats_up"
    |
    v
Suavizacao EMA: Media movel exponencial (janela=10, alpha=0.2)
    |
    v
Contador de Repeticoes: Maquina de estados com histerese (enter=6, exit=4)
    |
    v
UI Update + TextToSpeech
```

---

## 2. Stack Tecnologico

| Componente | Tecnologia | Versao |
|---|---|---|
| Deteccao de Pose | Google MLKit Pose Detection | 17.0.1-beta6 |
| Camera | AndroidX CameraX | 1.1.0-alpha09 |
| Linguagem (logica ML) | Java | - |
| Linguagem (UI/App) | Kotlin | - |
| Arquitetura | MVVM (ViewModel + LiveData) | - |
| Banco de Dados | Room (SQLite) | - |
| Injecao de Dependencia | Dagger Hilt | - |
| Navegacao | Android Navigation Components | - |

### Dependencias Gradle

```gradle
// Pose Detection
implementation 'com.google.mlkit:pose-detection:17.0.1-beta6'
implementation 'com.google.mlkit:pose-detection-accurate:17.0.1-beta6'

// CameraX
implementation "androidx.camera:camera-core:1.1.0-alpha09"
implementation "androidx.camera:camera-camera2:1.1.0-alpha09"
implementation "androidx.camera:camera-lifecycle:1.1.0-alpha09"
implementation 'androidx.camera:camera-view:1.0.0-alpha29'

// Utilitarios
implementation 'com.google.guava:guava:27.1-android'
```

---

## 3. Pipeline Completo de Deteccao

### Fluxo por Frame

1. **CameraX** captura um frame via `ImageAnalysis.Analyzer`
2. O frame e convertido para `InputImage` do MLKit
3. **MLKit PoseDetector** (modo STREAM) retorna 33 landmarks 3D (x, y, z)
4. Os landmarks sao passados para `PoseClassifierProcessor.getPoseResult(pose)`
5. Internamente:
   - `PoseClassifier.classify(pose)` gera um `ClassificationResult` bruto
   - `EMASmoothing.getSmoothedResult()` suaviza temporalmente
   - `RepetitionCounter.addClassificationResult()` atualiza a contagem
6. O resultado (string "pushups_down : 5 reps") e parseado na UI
7. Os contadores de pushups/squats sao atualizados na tela

---

## 4. Deteccao de Pose (MLKit)

### Configuracao do Detector

```kotlin
val options = PoseDetectorOptions.Builder()
    .setDetectorMode(PoseDetectorOptions.STREAM_MODE)  // Otimizado para video
    .build()

val poseDetector = PoseDetection.getClient(options)
```

### Processamento do Frame

```kotlin
val image = InputImage.fromMediaImage(mediaImage, imageProxy.imageInfo.rotationDegrees)
poseDetector.process(image)
    .continueWith(classificationExecutor) { results ->
        val pose = results.getResult()
        val classificationResult = poseClassifierProcessor.getPoseResult(pose)
        PoseWithClassification(pose, classificationResult)
    }
```

### Landmarks do MLKit

O MLKit retorna **33 landmarks** para o corpo humano, cada um com coordenadas (x, y, z):

```
0: NOSE                   17: LEFT_PINKY
1: LEFT_EYE_INNER         18: RIGHT_PINKY
2: LEFT_EYE               19: LEFT_INDEX
3: LEFT_EYE_OUTER         20: RIGHT_INDEX
4: RIGHT_EYE_INNER        21: LEFT_THUMB
5: RIGHT_EYE              22: RIGHT_THUMB
6: RIGHT_EYE_OUTER        23: LEFT_HIP
7: LEFT_EAR               24: RIGHT_HIP
8: RIGHT_EAR              25: LEFT_KNEE
9: LEFT_MOUTH              26: RIGHT_KNEE
10: RIGHT_MOUTH            27: LEFT_ANKLE
11: LEFT_SHOULDER          28: RIGHT_ANKLE
12: RIGHT_SHOULDER         29: LEFT_HEEL
13: LEFT_ELBOW             30: RIGHT_HEEL
14: RIGHT_ELBOW            31: LEFT_FOOT_INDEX
15: LEFT_WRIST             32: RIGHT_FOOT_INDEX
16: RIGHT_WRIST
```

**Importante:** O eixo Z do MLKit e menos preciso que X e Y. Por isso o classificador usa peso menor para Z (0.2 vs 1.0 para X e Y).

---

## 5. Normalizacao e Embedding da Pose

### 5.1 Normalizacao (Tornar invariante a posicao/escala)

Antes de classificar, a pose e normalizada para que a classificacao nao dependa de:
- **Posicao** do usuario na imagem (translacao)
- **Distancia** do usuario a camera (escala)

#### Algoritmo de Normalizacao

```java
private static List<PointF3D> normalize(List<PointF3D> landmarks) {
    List<PointF3D> normalizedLandmarks = new ArrayList<>(landmarks);

    // PASSO 1: Centralizar no ponto medio entre os quadris
    PointF3D center = average(LEFT_HIP, RIGHT_HIP);
    subtractAll(center, normalizedLandmarks);  // Todos os pontos relativos ao centro dos quadris

    // PASSO 2: Escalar pelo tamanho da pose
    multiplyAll(normalizedLandmarks, 1 / getPoseSize(normalizedLandmarks));

    // PASSO 3: Multiplicar por 100 (facilita debug, nao afeta classificacao)
    multiplyAll(normalizedLandmarks, 100);

    return normalizedLandmarks;
}
```

#### Calculo do Tamanho da Pose

O "tamanho" da pose e usado como fator de escala. E calculado como o **maximo** entre:
- `distancia(centro_quadris, centro_ombros) × 2.5` (tamanho do torso com multiplicador)
- A maior distancia entre o centro dos quadris e qualquer landmark

```java
private static float getPoseSize(List<PointF3D> landmarks) {
    PointF3D hipsCenter = average(LEFT_HIP, RIGHT_HIP);
    PointF3D shouldersCenter = average(LEFT_SHOULDER, RIGHT_SHOULDER);

    // Tamanho do torso (distancia L2 apenas em 2D, sem Z)
    float torsoSize = l2Norm2D(subtract(hipsCenter, shouldersCenter));

    // Piso minimo: torso × 2.5
    float maxDistance = torsoSize * 2.5f;

    // Verificar se algum membro se estende alem do piso
    for (PointF3D landmark : landmarks) {
        float distance = l2Norm2D(subtract(hipsCenter, landmark));
        if (distance > maxDistance) {
            maxDistance = distance;
        }
    }
    return maxDistance;
}
```

**Constante critica:** `TORSO_MULTIPLIER = 2.5f` - Determinada experimentalmente.

### 5.2 Embedding (Vetor de Features)

Apos normalizar, a pose e convertida em um **vetor de 23 distancias 3D** (cada distancia e um vetor 3D, entao o embedding total tem 23 × 3 = 69 floats). Estas distancias sao calculadas entre pares de articulacoes especificos, agrupados por numero de articulacoes entre os pares:

```java
private static List<PointF3D> getEmbedding(List<PointF3D> lm) {
    List<PointF3D> embedding = new ArrayList<>();

    // === UMA ARTICULACAO DE DISTANCIA ===

    // Torso: centro dos quadris → centro dos ombros
    embedding.add(subtract(
        average(LEFT_HIP, RIGHT_HIP),
        average(LEFT_SHOULDER, RIGHT_SHOULDER)
    ));

    // Bracos superiores: ombro → cotovelo
    embedding.add(subtract(LEFT_SHOULDER, LEFT_ELBOW));
    embedding.add(subtract(RIGHT_SHOULDER, RIGHT_ELBOW));

    // Antebracos: cotovelo → pulso
    embedding.add(subtract(LEFT_ELBOW, LEFT_WRIST));
    embedding.add(subtract(RIGHT_ELBOW, RIGHT_WRIST));

    // Coxas: quadril → joelho
    embedding.add(subtract(LEFT_HIP, LEFT_KNEE));
    embedding.add(subtract(RIGHT_HIP, RIGHT_KNEE));

    // Canelas: joelho → tornozelo
    embedding.add(subtract(LEFT_KNEE, LEFT_ANKLE));
    embedding.add(subtract(RIGHT_KNEE, RIGHT_ANKLE));

    // === DUAS ARTICULACOES DE DISTANCIA ===

    // Braco inteiro: ombro → pulso
    embedding.add(subtract(LEFT_SHOULDER, LEFT_WRIST));
    embedding.add(subtract(RIGHT_SHOULDER, RIGHT_WRIST));

    // Perna inteira: quadril → tornozelo
    embedding.add(subtract(LEFT_HIP, LEFT_ANKLE));
    embedding.add(subtract(RIGHT_HIP, RIGHT_ANKLE));

    // === QUATRO ARTICULACOES DE DISTANCIA ===

    // Diagonal corpo: quadril → pulso (bracos em relacao ao quadril)
    embedding.add(subtract(LEFT_HIP, LEFT_WRIST));
    embedding.add(subtract(RIGHT_HIP, RIGHT_WRIST));

    // === CINCO ARTICULACOES DE DISTANCIA ===

    // Diagonal longa: ombro → tornozelo
    embedding.add(subtract(LEFT_SHOULDER, LEFT_ANKLE));
    embedding.add(subtract(RIGHT_SHOULDER, RIGHT_ANKLE));

    // Quadril → pulso (repetido - presente no codigo original)
    embedding.add(subtract(LEFT_HIP, LEFT_WRIST));
    embedding.add(subtract(RIGHT_HIP, RIGHT_WRIST));

    // === DISTANCIAS CRUZADAS (cross-body) ===

    // Distancia entre cotovelos
    embedding.add(subtract(LEFT_ELBOW, RIGHT_ELBOW));
    // Distancia entre joelhos
    embedding.add(subtract(LEFT_KNEE, RIGHT_KNEE));
    // Distancia entre pulsos
    embedding.add(subtract(LEFT_WRIST, RIGHT_WRIST));
    // Distancia entre tornozelos
    embedding.add(subtract(LEFT_ANKLE, RIGHT_ANKLE));

    return embedding;  // 23 vetores 3D
}
```

**Por que usar distancias entre pares em vez de landmarks brutos?**
- Distancias sao naturalmente **invariantes a translacao**
- Capturam a **configuracao relativa** do corpo
- As distancias "cross-body" capturam simetria e abertura dos membros

---

## 6. Classificacao K-NN

### Parametros do Classificador

```java
MAX_DISTANCE_TOP_K = 30    // 1o filtro: manter os 30 mais proximos por distancia maxima
MEAN_DISTANCE_TOP_K = 10   // 2o filtro: manter os 10 mais proximos por distancia media
AXES_WEIGHTS = (1, 1, 0.2) // Peso menor para o eixo Z (menos confiavel)
```

### Algoritmo em Dois Estagios

O classificador usa uma abordagem de **filtragem em cascata** para robustez:

#### Estagio 1: Filtro por Distancia Maxima (remover outliers)

Para cada amostra de treinamento, calcula a **maior diferenca absoluta** (maxAbs) entre qualquer par de features. Isso garante que nenhuma articulacao individual esteja muito diferente.

```java
// Para cada amostra de treinamento:
float originalMax = 0;
float flippedMax = 0;
for (int i = 0; i < embedding.size(); i++) {
    // maxAbs retorna max(|dx|, |dy|, |dz|) da diferenca entre features
    originalMax = max(originalMax,
        maxAbs(multiply(subtract(embedding[i], sampleEmbedding[i]), axesWeights)));
    flippedMax = max(flippedMax,
        maxAbs(multiply(subtract(flippedEmbedding[i], sampleEmbedding[i]), axesWeights)));
}
// Usar o menor entre original e espelhado (invariancia horizontal)
distance = min(originalMax, flippedMax);
// Manter apenas os 30 com menor distancia maxima
```

**Por que espelhar?** O app cria uma versao espelhada horizontalmente (`x * -1`) da pose para ser invariante ao fato do usuario estar virado para a esquerda ou direita.

#### Estagio 2: Filtro por Distancia Media (refinamento)

Dos 30 sobreviventes, calcula a **soma absoluta** (L1 norm ponderada) de todas as features:

```java
// Para cada sobrevivente do estagio 1:
float originalSum = 0;
float flippedSum = 0;
for (int i = 0; i < embedding.size(); i++) {
    // sumAbs retorna |dx| + |dy| + |dz|
    originalSum += sumAbs(multiply(subtract(embedding[i], sampleEmbedding[i]), axesWeights));
    flippedSum += sumAbs(multiply(subtract(flippedEmbedding[i], sampleEmbedding[i]), axesWeights));
}
float meanDistance = min(originalSum, flippedSum) / (embedding.size() * 2);
// Manter apenas os 10 com menor distancia media
```

#### Calculo de Confianca

A confianca para cada classe e simplesmente **quantas vezes a classe aparece nos 10 vizinhos mais proximos**:

```java
// Para cada vizinho nos top 10:
result.incrementClassConfidence(vizinho.getClassName());
// Resultado: mapa { "pushups_down": 7, "pushups_up": 2, "squats_down": 1 }
```

A confianca maxima possivel e **10** (todos os 10 vizinhos sao da mesma classe).

### Operacoes Matematicas Auxiliares

```java
// Subtracao de pontos 3D
subtract(b, a) → (a.x - b.x, a.y - b.y, a.z - b.z)

// Multiplicacao ponto-a-ponto (para pesos dos eixos)
multiply(a, weights) → (a.x * w.x, a.y * w.y, a.z * w.z)

// Maximo absoluto (usado no estagio 1)
maxAbs(p) → max(|p.x|, |p.y|, |p.z|)

// Soma absoluta (usado no estagio 2)
sumAbs(p) → |p.x| + |p.y| + |p.z|

// Norma L2 2D (usado para escala)
l2Norm2D(p) → sqrt(p.x^2 + p.y^2)

// Media de dois pontos
average(a, b) → ((a.x+b.x)/2, (a.y+b.y)/2, (a.z+b.z)/2)
```

---

## 7. Suavizacao Temporal (EMA Smoothing)

Para evitar oscilacoes frame-a-frame na classificacao, o app aplica um filtro de **Media Movel Exponencial (EMA)** sobre uma janela deslizante dos ultimos 10 frames.

### Parametros

```java
WINDOW_SIZE = 10   // Janela dos ultimos 10 frames
ALPHA = 0.2f       // Taxa de decaimento (frames recentes pesam mais)
```

### Algoritmo

```java
public ClassificationResult getSmoothedResult(ClassificationResult newResult) {
    // Manter janela de tamanho fixo (10)
    if (window.size() == windowSize) {
        window.pollLast();    // Remover o mais antigo
    }
    window.addFirst(newResult);  // Inserir o mais recente no inicio

    // Para cada classe presente em qualquer frame da janela:
    for (String className : allClasses) {
        float factor = 1.0;
        float topSum = 0;
        float bottomSum = 0;

        // Iterar do mais recente ao mais antigo
        for (ClassificationResult result : window) {
            float value = result.getClassConfidence(className);

            topSum += factor * value;
            bottomSum += factor;

            // Decaimento exponencial: cada frame mais antigo pesa 0.8x o anterior
            factor *= (1.0 - alpha);  // factor *= 0.8
        }

        smoothedConfidence = topSum / bottomSum;
    }
    return smoothedResult;
}
```

### Exemplo Numerico

Se `alpha = 0.2` e os ultimos 5 frames tiveram confiancas `[8, 7, 6, 3, 2]` para `pushups_down`:

```
Pesos:  [1.0,  0.8,  0.64, 0.512, 0.4096]
Valores: [8,    7,    6,    3,     2]

topSum    = 1.0*8 + 0.8*7 + 0.64*6 + 0.512*3 + 0.4096*2
          = 8 + 5.6 + 3.84 + 1.536 + 0.8192
          = 19.7952

bottomSum = 1.0 + 0.8 + 0.64 + 0.512 + 0.4096
          = 3.3616

smoothed  = 19.7952 / 3.3616 = 5.89
```

Isso suaviza transicoes abruptas e evita contagens falsas.

---

## 8. Contagem de Repeticoes

### Maquina de Estados com Histerese

O `RepetitionCounter` usa um sistema simples de **dois limiares** para contar repeticoes:

```java
ENTER_THRESHOLD = 6.0f   // Confianca acima de 6 → pessoa ENTROU na posicao
EXIT_THRESHOLD  = 4.0f   // Confianca abaixo de 4 → pessoa SAIU da posicao → contar!
```

### Algoritmo

```java
public int addClassificationResult(ClassificationResult result) {
    float poseConfidence = result.getClassConfidence(className);

    if (!poseEntered) {
        // Aguardando a pessoa entrar na posicao
        poseEntered = poseConfidence > enterThreshold;  // > 6.0
        return numRepeats;
    }

    // Pessoa ja esta na posicao, aguardando ela sair
    if (poseConfidence < exitThreshold) {  // < 4.0
        numRepeats++;         // CONTA UMA REPETICAO!
        poseEntered = false;  // Reset para aguardar proxima entrada
    }

    return numRepeats;
}
```

### Diagrama da Maquina de Estados

```
                    confianca > 6.0
    [IDLE] ─────────────────────────────→ [POSE_ENTERED]
      ^                                        |
      |                                        |
      |          confianca < 4.0               |
      └────────── numRepeats++ ←───────────────┘
```

### Fluxo para Flexao (Pushup)

A classe monitorada e `pushups_down` (posicao de flexao abaixada):

```
Frame 1:  Pessoa de pe          → pushups_down conf = 1.2  → IDLE
Frame 2:  Descendo              → pushups_down conf = 3.5  → IDLE
Frame 3:  Quase embaixo         → pushups_down conf = 5.8  → IDLE
Frame 4:  Embaixo completamente → pushups_down conf = 7.3  → ENTERED! (> 6.0)
Frame 5:  Ainda embaixo         → pushups_down conf = 8.1  → Aguardando saida
Frame 6:  Subindo               → pushups_down conf = 5.2  → Aguardando (> 4.0)
Frame 7:  Quase em cima         → pushups_down conf = 3.1  → SAIU! COUNT++ (< 4.0)
Frame 8:  Em pe novamente       → pushups_down conf = 0.8  → IDLE, pronto para proxima
```

### Por que usar histerese (gap de 2.0)?

O gap entre os limiares de entrada (6.0) e saida (4.0) evita **contagens multiplas** quando a confianca oscila em torno de um unico valor. Sem esse gap, uma confianca flutuando entre 5.8 e 6.2 poderia gerar dezenas de contagens falsas.

### Classes Monitoradas

O app cria um `RepetitionCounter` para cada classe "down":

```java
PUSHUPS_CLASS = "pushups_down"  // Conta quando entra e sai da posicao abaixada
SQUATS_CLASS = "squats_down"    // Conta quando entra e sai da posicao agachada
```

**Importante:** A contagem e feita na posicao "down" (abaixada), nao "up". Isso porque a posicao abaixada e mais distinta e facil de classificar.

---

## 9. Dados de Treinamento (CSV)

### Formato do Arquivo

O arquivo `fitness_pose_samples.csv` contem 812 amostras com o formato:

```
NomeDaImagem,NomeDaClasse,X1,Y1,Z1,X2,Y2,Z2,...,X33,Y33,Z33
```

- **NomeDaImagem:** Identificador da amostra (ex: `pushups_down_001`)
- **NomeDaClasse:** Uma de 4 classes:
  - `pushups_up` (201 amostras) - Posicao alta da flexao
  - `pushups_down` (195 amostras) - Posicao baixa da flexao
  - `squats_up` (191 amostras) - Posicao em pe do agachamento
  - `squats_down` (225 amostras) - Posicao agachada
- **X1..Z33:** 33 landmarks × 3 coordenadas = 99 valores float

### Total: 812 amostras (101 valores por linha: nome + classe + 99 coordenadas)

### Parsing do CSV

```java
public static PoseSample getPoseSample(String csvLine, String separator) {
    List<String> tokens = Splitter.onPattern(separator).splitToList(csvLine);

    // Validar: 33 landmarks * 3 coords + 2 (nome + classe) = 101 tokens
    if (tokens.size() != (33 * 3) + 2) return null;

    String name = tokens.get(0);
    String className = tokens.get(1);
    List<PointF3D> landmarks = new ArrayList<>();

    for (int i = 2; i < tokens.size(); i += 3) {
        landmarks.add(PointF3D.from(
            Float.parseFloat(tokens.get(i)),      // X
            Float.parseFloat(tokens.get(i + 1)),   // Y
            Float.parseFloat(tokens.get(i + 2))    // Z
        ));
    }

    return new PoseSample(name, className, landmarks);
}
```

**Nota:** O embedding e pre-calculado no construtor de `PoseSample`, entao o custo de normalizacao + embedding so acontece uma vez no carregamento.

---

## 10. Integracao Camera → Classificacao → UI

### Fluxo Completo no Fragment Camera

O fragment `Camera.kt` orquestra todo o pipeline:

#### 1. Inicializacao do Classificador

```kotlin
// No CameraViewModel, o classificador e inicializado:
poseClassifierProcessor = PoseClassifierProcessor(context, isStreamMode = true)
```

Isso carrega o CSV, cria o `PoseClassifier`, `EMASmoothing`, e dois `RepetitionCounter` (um para pushups_down, outro para squats_down).

#### 2. Processamento de Cada Frame

```kotlin
private fun processImageProxy(imageProxy: ImageProxy, graphicOverlay: GraphicOverlay?) {
    val mediaImage = imageProxy.image
    val image = InputImage.fromMediaImage(mediaImage, imageProxy.imageInfo.rotationDegrees)

    viewModel.poseDetector.process(image)
        .continueWith(classificationExecutor) { results ->
            val pose = results.getResult()
            val classificationResult = viewModel.poseClassifierProcessor!!.getPoseResult(pose)
            PoseWithClassification(pose, classificationResult)
        }
        .addOnSuccessListener(executor) { results ->
            // Parsear o resultado de classificacao
            // results.classificationResult e uma lista de strings como:
            // [0] = "pushups_down : 5 reps"
            // [1] = "pushups_down : 0.73 confidence"
            parseAndUpdateUI(results)
        }
}
```

#### 3. Parsing e Atualizacao da UI

O resultado do classificador vem como strings formatadas. O app faz parse delas:

```kotlin
// Formato: "pushups_down : 5 reps"
// Ao fazer split por espaco:  ["pushups_down", ":", "5", "reps"]
//                              hu_list[0]           hu_list[2]

if (hu_list[0] == "pushups_down" && pushups == true) {
    viewModel.pushups_cnt = hu_list[2].toInt()
    binding.tv1.text = "PUSHUPS: " + viewModel.pushups_cnt.toString()
}
else if (hu_list[0] == "squats_down" && squats == true) {
    viewModel.squats_cnt = hu_list[2].toInt()
    binding.tv2.text = "SQUATS: " + viewModel.squats_cnt.toString()
}
```

#### 4. Controle de Alternancia entre Exercicios

O app suporta contar pushups e squats na mesma sessao. A logica de alternancia:

```kotlin
// Se o exercicio atual muda (ex: de squats para pushups)
if (viewModel.now != "pushups") {
    viewModel.now = "pushups"
    viewModel.pushups++        // Contador interno de anuncios
    viewModel.squats = 0       // Reset do contador de anuncios do outro exercicio
}
// Se e o mesmo exercicio e a contagem aumentou
else if (viewModel.pushups_cnt < hu_list[2].toInt()) {
    viewModel.pushups++
}
```

---

## 11. Feedback por Voz (Text-to-Speech)

O app anuncia cada repeticao por voz:

```kotlin
// Inicializacao
text_to_speech = TextToSpeech(application) { status ->
    if (status != TextToSpeech.ERROR) {
        text_to_speech.setLanguage(Locale.UK)
    }
}

// Ao detectar nova repeticao:
var toSpeak = "Pushup number " + viewModel.pushups_cnt.toString()

// Apos as 3 primeiras, so fala o numero para ser mais breve
if (viewModel.pushups > 3) toSpeak = viewModel.pushups_cnt.toString()

if (!viewModel.mute) {
    text_to_speech.speak(toSpeak, TextToSpeech.QUEUE_FLUSH, null, null)
}
```

- Nas primeiras 3 repeticoes: "Pushup number 1", "Pushup number 2", "Pushup number 3"
- A partir da 4a: "4", "5", "6"...
- O usuario pode mutar/desmutar via botao na UI

Alem disso, o `PoseClassifierProcessor` tambem toca um **beep** via `ToneGenerator` quando uma repeticao e detectada:

```java
ToneGenerator tg = new ToneGenerator(AudioManager.STREAM_NOTIFICATION, 100);
tg.startTone(ToneGenerator.TONE_PROP_BEEP);
```

---

## 12. Persistencia de Dados

### Banco de Dados Room

```kotlin
// Entidade (tabela)
@Entity(tableName = "exercisecount_table")
data class Table(
    @PrimaryKey(autoGenerate = true) val id: Long = 0L,
    val dateTime: String,    // "10:30 AM - 15 - January, 2024"
    val duration: String,    // "Duration: Time: 2m30s"
    val pushups: String,     // "Pushups: 15"
    val squats: String       // "Squats: 20"
)

// DAO
@Dao
interface Dao {
    @Query("SELECT * FROM exercisecount_table ORDER BY id DESC")
    fun getAll(): LiveData<List<Table>>

    @Query("DELETE FROM exercisecount_table WHERE id = :id")
    suspend fun deletebyid(id: Long)

    @Insert
    suspend fun insert(table: Table)
}
```

### Salvamento ao Parar a Sessao

```kotlin
binding.cardStartStop?.setOnClickListener {
    if (viewModel.isStart) {
        val duration = (System.currentTimeMillis() / 1000) - viewModel.start_time
        val dateTime = TimeUtils.getTime() + " - " + TimeUtils.getDay() + " - "
                     + TimeUtils.getMonth() + ", " + TimeUtils.getYear()

        lifecycleScope.launch {
            viewModel.database.insert(Table(
                dateTime = dateTime,
                duration = "Duration: " + getTime(duration.toInt()),
                pushups = "Pushups: " + viewModel.pushups_cnt,
                squats = "Squats: " + viewModel.squats_cnt
            ))
        }

        // Navegar para tela de resultados
        val direction = CameraDirections.actionCameraToCountingStopped(
            viewModel.pushups_cnt, viewModel.squats_cnt, duration.toInt()
        )
        findNavController().navigate(direction)
    }
}
```

---

## 13. Codigo Completo de Cada Componente

### 13.1 ClassificationResult.java

Container que mapeia nome_da_classe → confianca:

```java
public class ClassificationResult {
    private final Map<String, Float> classConfidences = new HashMap<>();

    public float getClassConfidence(String className) {
        return classConfidences.containsKey(className)
            ? classConfidences.get(className) : 0;
    }

    public void incrementClassConfidence(String className) {
        classConfidences.put(className,
            classConfidences.containsKey(className)
                ? classConfidences.get(className) + 1 : 1);
    }

    public void putClassConfidence(String className, float confidence) {
        classConfidences.put(className, confidence);
    }

    public String getMaxConfidenceClass() {
        return max(classConfidences.entrySet(),
            (e1, e2) -> (int)(e1.getValue() - e2.getValue())).getKey();
    }

    public Set<String> getAllClasses() {
        return classConfidences.keySet();
    }
}
```

### 13.2 Utils.java - Operacoes Vetoriais

```java
public class Utils {
    public static PointF3D add(PointF3D a, PointF3D b) {
        return PointF3D.from(a.getX() + b.getX(), a.getY() + b.getY(), a.getZ() + b.getZ());
    }

    public static PointF3D subtract(PointF3D b, PointF3D a) {
        return PointF3D.from(a.getX() - b.getX(), a.getY() - b.getY(), a.getZ() - b.getZ());
    }

    public static PointF3D multiply(PointF3D a, float multiple) {
        return PointF3D.from(a.getX() * multiple, a.getY() * multiple, a.getZ() * multiple);
    }

    public static PointF3D multiply(PointF3D a, PointF3D multiple) {
        return PointF3D.from(
            a.getX() * multiple.getX(),
            a.getY() * multiple.getY(),
            a.getZ() * multiple.getZ());
    }

    public static PointF3D average(PointF3D a, PointF3D b) {
        return PointF3D.from(
            (a.getX() + b.getX()) * 0.5f,
            (a.getY() + b.getY()) * 0.5f,
            (a.getZ() + b.getZ()) * 0.5f);
    }

    public static float l2Norm2D(PointF3D point) {
        return (float) Math.hypot(point.getX(), point.getY());
    }

    public static float maxAbs(PointF3D point) {
        return max(Math.abs(point.getX()), Math.abs(point.getY()), Math.abs(point.getZ()));
    }

    public static float sumAbs(PointF3D point) {
        return Math.abs(point.getX()) + Math.abs(point.getY()) + Math.abs(point.getZ());
    }

    public static void subtractAll(PointF3D p, List<PointF3D> pointsList) {
        ListIterator<PointF3D> it = pointsList.listIterator();
        while (it.hasNext()) { it.set(subtract(p, it.next())); }
    }

    public static void multiplyAll(List<PointF3D> pointsList, float multiple) {
        ListIterator<PointF3D> it = pointsList.listIterator();
        while (it.hasNext()) { it.set(multiply(it.next(), multiple)); }
    }

    public static void multiplyAll(List<PointF3D> pointsList, PointF3D multiple) {
        ListIterator<PointF3D> it = pointsList.listIterator();
        while (it.hasNext()) { it.set(multiply(it.next(), multiple)); }
    }
}
```

### 13.3 PoseClassifierProcessor.java - Orquestrador

```java
public class PoseClassifierProcessor {
    private static final String POSE_SAMPLES_FILE = "pose/fitness_pose_samples.csv";
    private static final String PUSHUPS_CLASS = "pushups_down";
    private static final String SQUATS_CLASS = "squats_down";

    private EMASmoothing emaSmoothing;
    private List<RepetitionCounter> repCounters;
    private PoseClassifier poseClassifier;
    private String lastRepResult;

    public PoseClassifierProcessor(Context context, boolean isStreamMode) {
        if (isStreamMode) {
            emaSmoothing = new EMASmoothing();
            repCounters = new ArrayList<>();
            lastRepResult = "";
        }
        loadPoseSamples(context);  // Carrega CSV e cria classificador
    }

    private void loadPoseSamples(Context context) {
        List<PoseSample> poseSamples = new ArrayList<>();
        BufferedReader reader = new BufferedReader(
            new InputStreamReader(context.getAssets().open(POSE_SAMPLES_FILE)));
        String csvLine = reader.readLine();
        while (csvLine != null) {
            PoseSample sample = PoseSample.getPoseSample(csvLine, ",");
            if (sample != null) poseSamples.add(sample);
            csvLine = reader.readLine();
        }
        poseClassifier = new PoseClassifier(poseSamples);
        if (isStreamMode) {
            for (String className : new String[]{PUSHUPS_CLASS, SQUATS_CLASS}) {
                repCounters.add(new RepetitionCounter(className));
            }
        }
    }

    public List<String> getPoseResult(Pose pose) {
        List<String> result = new ArrayList<>();
        ClassificationResult classification = poseClassifier.classify(pose);

        if (isStreamMode) {
            // 1. Suavizar
            classification = emaSmoothing.getSmoothedResult(classification);

            // 2. Se nao detectou pose, retorna ultimo resultado
            if (pose.getAllPoseLandmarks().isEmpty()) {
                result.add(lastRepResult);
                return result;
            }

            // 3. Atualizar contadores
            for (RepetitionCounter repCounter : repCounters) {
                int repsBefore = repCounter.getNumRepeats();
                int repsAfter = repCounter.addClassificationResult(classification);
                if (repsAfter > repsBefore) {
                    // Beep de notificacao
                    new ToneGenerator(AudioManager.STREAM_NOTIFICATION, 100)
                        .startTone(ToneGenerator.TONE_PROP_BEEP);
                    lastRepResult = repCounter.getClassName() + " : " + repsAfter + " reps";
                    break;
                }
            }
            result.add(lastRepResult);
        }

        // 4. Adicionar classe com maior confianca
        if (!pose.getAllPoseLandmarks().isEmpty()) {
            String maxClass = classification.getMaxConfidenceClass();
            float confidence = classification.getClassConfidence(maxClass)
                             / poseClassifier.confidenceRange();
            result.add(maxClass + " : " + confidence + " confidence");
        }

        return result;
    }
}
```

---

## 14. Como Replicar em Outro App

### Passo a Passo para Implementar do Zero

#### 1. Deteccao de Pose

- Use **Google MLKit Pose Detection** (Android/iOS), **MediaPipe** (multiplataforma), ou **PoseNet/MoveNet** (TensorFlow.js para web)
- O essencial e obter **33 landmarks 3D** (ou pelo menos os landmarks de ombros, cotovelos, pulsos, quadris, joelhos e tornozelos)
- Configure em modo **STREAM** para video em tempo real

#### 2. Criar Dados de Treinamento

- Grave videos de pessoas fazendo o exercicio desejado
- Extraia landmarks para cada frame usando o detector de pose
- Rotule cada frame com a classe correta (ex: `pushups_down`, `pushups_up`)
- Salve em CSV no formato: `nome,classe,x1,y1,z1,...,x33,y33,z33`
- **Recomendacao:** ~200 amostras por classe, com variacao de pessoas, angulos e iluminacao
- As 4 classes basicas deste app: `pushups_up`, `pushups_down`, `squats_up`, `squats_down`

#### 3. Implementar a Normalizacao

```pseudocode
funcao normalize(landmarks):
    centro = media(left_hip, right_hip)
    landmarks = landmarks - centro  // Centralizar

    torso = distancia_2d(media(left_hip, right_hip), media(left_shoulder, right_shoulder))
    tamanho = max(torso * 2.5, max_distancia_de_qualquer_landmark_ao_centro)
    landmarks = landmarks / tamanho  // Escalar
    landmarks = landmarks * 100      // Opcional: facilita debug

    retornar landmarks
```

#### 4. Implementar o Embedding

```pseudocode
funcao embedding(landmarks):
    distancias = []

    // 9 distancias de 1 articulacao
    distancias.add(centro_quadris - centro_ombros)
    distancias.add(left_shoulder - left_elbow)
    distancias.add(right_shoulder - right_elbow)
    distancias.add(left_elbow - left_wrist)
    distancias.add(right_elbow - right_wrist)
    distancias.add(left_hip - left_knee)
    distancias.add(right_hip - right_knee)
    distancias.add(left_knee - left_ankle)
    distancias.add(right_knee - right_ankle)

    // 4 distancias de 2 articulacoes
    distancias.add(left_shoulder - left_wrist)
    distancias.add(right_shoulder - right_wrist)
    distancias.add(left_hip - left_ankle)
    distancias.add(right_hip - right_ankle)

    // 2 distancias de 4 articulacoes
    distancias.add(left_hip - left_wrist)
    distancias.add(right_hip - right_wrist)

    // 4 distancias de 5 articulacoes
    distancias.add(left_shoulder - left_ankle)
    distancias.add(right_shoulder - right_ankle)
    distancias.add(left_hip - left_wrist)      // repetido no original
    distancias.add(right_hip - right_wrist)     // repetido no original

    // 4 distancias cross-body
    distancias.add(left_elbow - right_elbow)
    distancias.add(left_knee - right_knee)
    distancias.add(left_wrist - right_wrist)
    distancias.add(left_ankle - right_ankle)

    retornar distancias  // 23 vetores 3D
```

#### 5. Implementar o Classificador K-NN

```pseudocode
funcao classificar(pose_embedding, amostras_treinamento):
    // Espelhar horizontalmente para invariancia
    pose_espelhada = pose_embedding * (-1, 1, 1)
    emb_espelhado = calcular_embedding(pose_espelhada)

    // Estagio 1: Top 30 por distancia maxima
    para cada amostra em amostras_treinamento:
        dist_max_original = max de maxAbs(peso * (emb[i] - amostra.emb[i])) para todo i
        dist_max_flip = max de maxAbs(peso * (emb_flip[i] - amostra.emb[i])) para todo i
        distancia = min(dist_max_original, dist_max_flip)
    manter_top_30_menores_distancias()

    // Estagio 2: Top 10 por distancia media
    para cada sobrevivente nos 30:
        soma_original = soma de sumAbs(peso * (emb[i] - amostra.emb[i])) para todo i
        soma_flip = soma de sumAbs(peso * (emb_flip[i] - amostra.emb[i])) para todo i
        dist_media = min(soma_original, soma_flip) / (num_features * 2)
    manter_top_10_menores_distancias()

    // Contar votos
    contagem = {}
    para cada vizinho nos 10:
        contagem[vizinho.classe] += 1

    retornar contagem  // ex: {"pushups_down": 7, "squats_up": 3}
```

#### 6. Implementar Suavizacao EMA

```pseudocode
classe EMASmoother:
    janela = deque(maxsize=10)
    alpha = 0.2

    funcao suavizar(resultado):
        janela.push_front(resultado)

        para cada classe:
            fator = 1.0
            soma_ponderada = 0
            soma_pesos = 0
            para cada frame na janela (mais recente primeiro):
                soma_ponderada += fator * frame.confianca(classe)
                soma_pesos += fator
                fator *= 0.8  // (1 - alpha)
            resultado_suave[classe] = soma_ponderada / soma_pesos

        retornar resultado_suave
```

#### 7. Implementar Contador de Repeticoes

```pseudocode
classe ContadorRepeticoes:
    limiar_entrada = 6.0
    limiar_saida = 4.0
    entrou = false
    contagem = 0

    funcao processar(confianca):
        se NAO entrou:
            se confianca > 6.0:
                entrou = true
        senao:
            se confianca < 4.0:
                contagem += 1
                entrou = false
        retornar contagem
```

### Decisoes de Design Importantes

| Decisao | Escolha deste App | Alternativas |
|---|---|---|
| Metodo de classificacao | K-NN com embeddings | Angulos entre articulacoes, redes neurais (MLP, LSTM) |
| Feature engineering | Distancias entre pares de articulacoes | Angulos, coordenadas brutas, distancias relativas |
| Contagem | Maquina de estados com histerese | Deteccao de pico, redes recorrentes |
| Suavizacao | EMA com janela de 10 | Filtro mediano, Kalman, sem suavizacao |
| Invariancia de espelho | Flip horizontal do eixo X | Treinar com amostras espelhadas |
| Posicao monitorada | "down" (abaixada) | "up" (levantada), ambas |
| Peso do eixo Z | 0.2 (vs 1.0 para X e Y) | Ignorar Z completamente, peso igual |

### Ajustes Finos Recomendados

1. **ENTER_THRESHOLD e EXIT_THRESHOLD:** Ajustar se a contagem e muito sensivel (diminuir) ou pouco responsiva (aumentar)
2. **TORSO_MULTIPLIER:** Ajustar se a classificacao falha para pessoas com membros muito longos/curtos
3. **WINDOW_SIZE do EMA:** Aumentar para mais estabilidade (mas mais latencia), diminuir para mais responsividade
4. **ALPHA do EMA:** Aumentar para dar mais peso a frames recentes, diminuir para mais suavizacao
5. **Numero de amostras no CSV:** Mais amostras = melhor generalizacao, mas mais lento na classificacao
6. **Features do embedding:** Adicionar/remover distancias dependendo do exercicio (ex: para agachamento, focar mais nas pernas)

---

## Resumo

O app **nao usa calculo de angulos**. Em vez disso, compara a pose completa do corpo com um banco de ~812 poses de referencia usando K-NN. A robustez vem de:

1. **Normalizacao** (invariancia a posicao e escala)
2. **Espelhamento** (invariancia esquerda/direita)
3. **Embedding com 23 distancias** (captura a configuracao corporal)
4. **K-NN em 2 estagios** (filtra outliers antes de classificar)
5. **EMA Smoothing** (evita oscilacoes frame-a-frame)
6. **Histerese no contador** (evita contagens falsas)

Esta combinacao torna o sistema robusto o suficiente para uso em tempo real com a camera do celular.
