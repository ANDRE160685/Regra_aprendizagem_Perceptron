
Este código implementa um **Perceptron de Camada Única** (Single-Layer Perceptron), que é o tipo mais antigo e simples de rede neural artificial, inventado por Frank Rosenblatt em 1958.

No exemplo específico do código, ele está sendo treinado para aprender o comportamento de uma **porta lógica AND** (E).

---

## Como o código funciona por dentro?

O Perceptron funciona como um classificador linear simples. Ele tenta encontrar uma linha (ou hiperplano) que separe duas classes de dados (neste caso, as respostas `0` e `1`).

O algoritmo segue três fases bem claras:

### 1. Inicialização (`__init__`)

O modelo começa sem saber nada. Ele cria pesos aleatórios bem pequenos para cada entrada e define o viés (*bias*, que funciona como um ajuste de inclinação da linha) como zero. Ele também define a taxa de aprendizagem (eta) e o número máximo de épocas (rodadas de treino).

### 2. A Previsão (`predicao`)

Para decidir se a resposta é `0` ou `1`, o neurônio faz o seguinte cálculo matemático:

1. **Soma Ponderada:** Multiplica cada entrada por seu respectivo peso e soma tudo, adicionando o viés no final.

z = (x_1 * w_1 + x_2 * w_2 + ...) + {bias}


2. **Função de Ativação:** Passa esse resultado por uma **função degrau** (Step Function). Se a soma for maior que zero, a resposta é `1`. Se for menor ou igual a zero, a resposta é `0`.

### 3. O Treinamento (`treinar`)

O algoritmo olha para cada linha da tabela verdade do AND e faz uma previsão. Se ele errar, ele ajusta os pesos usando a **Regra de Aprendizado do Perceptron**:

Delta_w = eta * {entrada} * {erro}

* Se o modelo previu `0` mas o correto era `1`, o erro é positivo e os pesos aumentam.
* Se previu `1` mas o correto era `0`, o erro é negativo e os pesos diminuem.
* Se ele acertar, o erro é zero e os pesos não mudam.

Esse processo se repete a cada época. Se ele passar por todas as entradas sem cometer nenhum erro (`erros_na_epoca == 0`), o código exibe que o modelo **convergiu** (ou seja, aprendeu perfeitamente a lógica) e encerra o treino antes do limite de épocas.

---

## O Problema Escolhido: A Porta AND

A porta lógica AND só devolve `1` se **todas** as entradas forem `1`. O código passa exatamente essa matriz para o modelo:

| Entrada 1 (X_1) | Entrada 2 (X_2) | Saída Alvo (Y) |
| --- | --- | --- |
| 0 | 0 | **0** |
| 0 | 1 | **0** |
| 1 | 0 | **0** |
| 1 | 1 | **1** |

Como a porta AND é **linearmente separável** (é possível traçar uma linha reta em um gráfico para separar os pontos `0` dos pontos `1`), o Perceptron consegue resolver este problema com 100% de precisão em poucas épocas.

Esta é uma implementação simples e didática do Perceptron em Python puro (sem usar bibliotecas complexas como TensorFlow ou PyTorch), utilizando apenas o numpy para facilitar as operações matemáticas.

código dissecado linha por linha. Para facilitar, dividi a explicação nas 4 grandes partes que compõem o script: a **Inicialização**, a **Previsão**, o **Treinamento** e a **Execução Prática**.

---

## Parte 1: Estrutura e Inicialização (O "Cérebro" do Perceptron)

```python
import numpy as np

```

* **O que faz:** Importa a biblioteca `numpy` e dá a ela o apelido de `np`.
* **Por que importa:** O NumPy é a biblioteca padrão em Python para computação científica. Ele permite fazer cálculos matemáticos com matrizes e vetores de forma extremamente rápida.

```python
class Perceptron:

```

* **O que faz:** Cria uma classe chamada `Perceptron`.
* **Por que importa:** Em programação orientada a objetos, a classe funciona como um molde. Esse molde vai guardar as características (pesos, taxa de aprendizagem) e as ações (predição, treino) do nosso neurônio.

```python
    def __init__(self, num_entradas, taxa_aprendizagem=0.1, epocas=10):

```

* **O que faz:** É o construtor da classe. Ele roda automaticamente assim que criamos o Perceptron.
* **Parâmetros:**
* `self`: Refere-se ao próprio objeto que está sendo criado.
* `num_entradas`: Quantas informações o neurônio vai receber por vez (no nosso caso, serão 2: x_1 e x_2).
* `taxa_aprendizagem=0.1`: O nosso eta (visto na fórmula anterior). Se ninguém informar um valor, o padrão será `0.1`.
* `epocas=10`: O número máximo de vezes que o algoritmo vai ler todo o conjunto de dados. O padrão é `10`.



```python
        self.pesos = np.random.randn(num_entradas) * 0.01

```

* **O que faz:** Cria um vetor contendo os pesos iniciais (um peso para cada entrada).
* **Detalhe técnico:** `np.random.randn` gera números aleatórios baseados em uma distribuição normal. Multiplicamos por `0.01` para que esses números comecem bem pequenos (próximos de zero), o que ajuda na estabilidade inicial do treino.

```python
        self.bias = 0.0

```

* **O que faz:** Inicializa o viés (*bias*) zerado. O bias funciona como uma espécie de "ajuste de calibração" para deslocar a linha de decisão caso os dados exijam.

```python
        self.eta = taxa_aprendizagem

```

* **O que faz:** Salva a taxa de aprendizagem dentro do objeto (`self.eta`) para que ela possa ser acessada em qualquer outra parte da classe.

```python
        self.epocas = epocas

```

* **O que faz:** Salva o número de épocas dentro do objeto para uso posterior.

---

## Parte 2: A Predição (A Tomada de Decisão)

```python
    def predicao(self, entradas):

```

* **O que faz:** Define a função que recebe um padrão de entrada (ex: `[1, 0]`) e tenta adivinhar o resultado (`0` ou `1`).

```python
        soma_ponderada = np.dot(entradas, self.pesos) + self.bias

```

* **O que faz:** Calcula a fórmula clássica do neurônio artificial.
* **Detalhe técnico:** O `np.dot` faz o **produto escalar**, multiplicando cada entrada pelo seu peso respectivo e somando tudo: ((x_1 * w_1) + (x_2 * w_2) + (...) ). No final, ele soma o `self.bias`.

```python
        return 1 if soma_ponderada > 0 else 0

```

* **O que faz:** Esta é a nossa **Função de Ativação Degrau**.
* **A lógica:** Se a `soma_ponderada` for estritamente maior que zero, o neurônio "dispara" e retorna `1`. Se for menor ou igual a zero, ele retorna `0`.

---

## Parte 3: O Algoritmo de Treino (A Aprendizagem)

```python
    def treinar(self, dados_treino, alvos):

```

* **O que faz:** Abre a função principal de aprendizado, que recebe a matriz de dados (`dados_treino`) e as respostas corretas (`alvos`).

```python
        for epoca in range(self.epocas):

```

* **O que faz:** Inicia o loop principal. Tudo o que estiver dentro dele vai se repetir de acordo com a quantidade de épocas definidas (ex: 10 vezes).

```python
            print(f"--- Época {epoca + 1} ---")

```

* **O que faz:** Apenas exibe visualmente no terminal em qual rodada de treinamento o algoritmo está.

```python
            erros_na_epoca = 0

```

* **O que faz:** Cria um contador zerado no início de cada época para monitorar quantos erros o Perceptron cometeu naquela rodada de leitura.

```python
            for entradas, alvo in zip(dados_treino, alvos):

```

* **O que faz:** Um loop interno que lê linha por linha os dados.
* **Detalhe técnico:** O `zip` junta os dados e as respostas. Em cada repetição, `entradas` recebe as características (ex: `[1, 1]`) e `alvo` recebe o gabarito (ex: `1`).

```python
                previsao = self.predicao(entradas)

```

* **O que faz:** O Perceptron analisa as `entradas` usando os pesos atuais e gera um palpite (`0` ou `1`), salvando em `previsao`.

```python
                erro = alvo - previsao

```

* **O que faz:** Aplica a fórmula matemática do erro: e_j = d_j - y_j. Subtrai o palpite da resposta real.

```python
                if erro != 0:

```

* **O que faz:** Verifica se o Perceptron errou. Se o erro for `0` (acerto), ele ignora as próximas linhas e passa para o próximo dado. Se for diferente de `0`, ele entra no bloco para se corrigir.

```python
                    erros_na_epoca += 1

```

* **O que faz:** Como houve um erro, soma `+1` no contador de erros da rodada.

```python
                    self.pesos += self.eta * entradas * erro

```

* **O que faz:** **A Regra do Perceptron na prática!** Atualiza os pesos somando a variação calculada pela fórmula Delta w = eta * x * erro.

```python
                    self.bias += self.eta * erro

```

* **O que faz:** Atualiza o viés de forma semelhante. Como a "entrada" do viés é conceitualmente sempre fixa em `1`, a fórmula fica simplificada apenas para Delta b = eta * erro.

```python
                print(f"Entrada: {entradas} | Alvo: {alvo} | Previsto: {previsao} | Erro: {erro}")

```

* **O que faz:** Exibe na tela o relatório detalhado daquela linha específica para você acompanhar o raciocínio da máquina.

```python
            print(f"Total de erros nesta época: {erros_na_epoca}\n")

```

* **O que faz:** Ao terminar de ler todos os dados daquela rodada, mostra o total acumulado de erros cometidos.

```python
            if erros_na_epoca == 0:

```

* **O que faz:** Checa se o Perceptron conseguiu passar por todos os dados sem errar nenhuma única vez.

```python
                print("O Perceptron convergiu (aprendeu tudo)!")
                break

```

* **O que faz:** Se não houve erros, significa que o aprendizado terminou com sucesso. O comando `break` interrompe o loop das épocas antes do tempo para poupar processamento.

---

## Parte 4: Definição dos Dados e Execução

```python
dados_treino = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])

```

* **O que faz:** Cria a matriz 4 * 2 com as combinações de entrada da tabela verdade do operador lógico **AND**.

```python
alvos = np.array([0, 0, 0, 1])

```

* **O que faz:** Cria o vetor de respostas esperadas. Note que a última linha `[1, 1]` é a única cujo alvo é `1`.

```python
modelo = Perceptron(num_entradas=2, taxa_aprendizagem=0.1, epocas=15)

```

* **O que faz:** Instancia o nosso objeto. Estamos criando um `modelo` de Perceptron que aceita 2 entradas por vez, vai ajustar seus pesos em passos de `0.1` e tentará aprender por no máximo `15` épocas.

```python
modelo.treinar(dados_treino, alvos)

```

* **O que faz:** Dispara a função de treinamento que destrinchamos na **Parte 3**. É aqui que a mágica acontece e as linhas começam a imprimir no terminal.

```python
print("\n=== Testando o Perceptron Treinado ===")
for entradas in dados_treino:
    resultado = modelo.predicao(entradas)
    print(f"Entrada: {entradas} -> Perceptron respondeu: {resultado}")

```

* **O que faz:** Após o término do treino, esse trecho faz o teste de validação final. Ele passa novamente as entradas pelo modelo (que agora já está com os pesos ajustados e calibrados) e imprime na tela o resultado gerado pelo algoritmo pronto para provar que ele de fato aprendeu a porta lógica.