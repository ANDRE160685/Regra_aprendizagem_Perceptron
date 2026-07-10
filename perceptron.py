import numpy as np

class Perceptron:
    def __init__(self, num_entradas, taxa_aprendizagem=0.1, epocas=10):
        # Inicializa os pesos com valores aleatórios pequenos e o bias em zero
        self.pesos = np.random.randn(num_entradas) * 0.01
        self.bias = 0.0
        self.eta = taxa_aprendizagem
        self.epocas = epocas

    def predicao(self, entradas):
        # Soma ponderada: (x1 * w1 + x2 * w2 + ...) + bias
        soma_ponderada = np.dot(entradas, self.pesos) + self.bias
        # Função de ativação Degrau (Step Function)
        return 1 if soma_ponderada > 0 else 0

    def treinar(self, dados_treino, alvos):
        for epoca in range(self.epocas):
            print(f"--- Época {epoca + 1} ---")
            erros_na_epoca = 0
            
            for entradas, alvo in zip(dados_treino, alvos):
                # 1. Faz a previsão (y_j)
                previsao = self.predicao(entradas)
                
                # 2. Calcula o erro (e_j = d_j - y_j)
                erro = alvo - previsao
                
                if erro != 0:
                    erros_na_epoca += 1
                    # 3. Aplica a Regra do Perceptron (Delta w = eta * x * e)
                    self.pesos += self.eta * entradas * erro
                    self.bias += self.eta * erro
                    
                print(f"Entrada: {entradas} | Alvo: {alvo} | Previsto: {previsao} | Erro: {erro}")
            
            print(f"Total de erros nesta época: {erros_na_epoca}\n")
            # Se não houver erros, a rede já aprendeu tudo
            if erros_na_epoca == 0:
                print("O Perceptron convergiu (aprendeu tudo)!")
                break

# --- Preparando os dados para praticar (Porta Lógica AND) ---

# Entradas possíveis (X1, X2)
dados_treino = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])

# Respostas desejadas / Gabarito (d_j)
alvos = np.array([0, 0, 0, 1])

# Criando o Perceptron com 2 entradas
modelo = Perceptron(num_entradas=2, taxa_aprendizagem=0.1, epocas=15)

# Treinando a rede
modelo.treinar(dados_treino, alvos)

# --- Testando o modelo treinado ---
print("\n=== Testando o Perceptron Treinado ===")
for entradas in dados_treino:
    resultado = modelo.predicao(entradas)
    print(f"Entrada: {entradas} -> Perceptron respondeu: {resultado}")