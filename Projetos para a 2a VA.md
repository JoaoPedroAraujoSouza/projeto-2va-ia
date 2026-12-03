# Projeto 2: Investigando Efeitos de um Hiperparâmetro em um Modelo de ML

## 1\. Visão Geral

O objetivo deste projeto é investigar empiricamente como a escolha de um hiperparâmetro impacta a capacidade de aprendizado e generalização de um modelo de Machine Learning.

Cada aluno (ou grupo) deverá escolher **um modelo**, **um hiperparâmetro principal** (testando **de 7 a 10 valores distintos** ao longo de uma faixa) e **um dataset**. O trabalho consiste em realizar experimentos sucessivos variando esse hiperparâmetro de modo a capturar claramente três cenários distintos:

1. **Underfitting** (modelo muito restrito ou simples)  
2. **Overfitting** (modelo altamente complexo que decora os dados, incluindo ruído)  
3. **Boa Generalização** (modelo com equilíbrio ideal)

Para cada valor testado do hiperparâmetro, a avaliação de desempenho deve ser rigorosa, utilizando **validação cruzada 5-fold** (5-fold Cross-Validation). Ao final, o relatório deve apontar explicitamente o valor exato do hiperparâmetro correspondente a cada um dos três cenários e justificar o comportamento observado com base nas métricas obtidas.

*Sugestão de ferramenta:* Recomenda-se o uso de **Python** em conjunto com a biblioteca **Scikit-learn**, que facilita a implementação dos modelos, métricas e da validação cruzada.

## 2\. Exemplos de Modelos e Hiperparâmetros Sugeridos

Basta escolher um modelo e um hiperparâmetro (para testar com 7-10 valores distintos dele). Quanto aos outros parâmetros, pode usar o valor default, ou escolher um valor e manter fixo em todo o experimento. Para cada hiperparâmetro, precisa variar de 7 a 10 valores.

* **Árvore de Decisão (`DecisionTreeClassifier`):**  
  * *Hiperparâmetro:* `max_depth` (Profundidade máxima da árvore)   
  * Ou `min_samples_leaf` (Mínimo de amostras por folha)  
* **KNN \- K-Vizinhos Mais Próximos (`KNeighborsClassifier`):**  
  * *Hiperparâmetro:* `n_neighbors` (K \- número de vizinhos)  
* **Perceptron Multicamadas / Rede Neural (`MLPClassifier`):**  
  * *Hiperparâmetro:* `hidden_layer_sizes` (indica quantidade de camadas ocultas e tamanho/número de neurônios em cada camada oculta); mas recomendo variar só a quantidade de neurônios ou uma camada específica  
  * Ou `alpha` (termo de regularização L2 / *weight decay*)  
  * Duas dicas para garantir que obtenha o *overfitting*: desativar o “*early stopping*” e usar uma quantidade alta de épocas de treinamento (`max_iter`).  
* **Floresta Aleatória / Random Forest (`RandomForestClassifier`):**  
  * *Hiperparâmetro:* `max_depth` (Profundidade máxima de cada árvore)   
  * Ou `min_samples_leaf` (Mínimo de amostras por folha, em cada árvore)  
  * Ou `max_features` (Quantidade de atributos usados para formar cada árvore da floresta)  
  * (Nota: não varie `n_estimators` para esse exercício específico)

## 3\. Sugestões de Datasets

Para facilitar a execução, priorize datasets limpos e acessíveis. Também é bom conseguir um dataset com algumas centenas de exemplos, pelo menos. Seguem algumas sugestões (mas você pode usar outro, se quiser). Lembrando que basta escolher um.

Todos os recomendados abaixo **já vêm nativos no Scikit-learn**, podendo ser carregados com uma única linha de código (`sklearn.datasets.load_*`), mas também podem ser encontrados publicamente no [UCI Machine Learning Repository](https://archive.ics.uci.edu/) ou OpenML.

1. **Breast Cancer Wisconsin (Diagnóstico)**  
   * *Onde encontrar:* Nativo no Scikit-learn (`from sklearn.datasets import load_breast_cancer`)  
   * *Características:* Classificação binária (569 amostras, 30 atributos)  
2. **Wine Recognition**  
   * *Onde encontrar:* Nativo no Scikit-learn (`from sklearn.datasets import load_wine`)  
   * *Características:* Multiclasse (178 amostras, 13 atributos)  
3. **Optical Recognition of Handwritten Digits**  
   * *Onde encontrar:* Nativo no Scikit-learn (`from sklearn.datasets import load_digits`)  
   * *Características:* Multiclasse (1.797 imagens de dimensões 8×8). Pelo seu tamanho, é bem interessante para testar redes neurais MLP.  
4. **Make Moons (Sintético)**  
   * *Onde encontrar:* Nativo no Scikit-learn (`from sklearn.datasets import make_moons`).  
   * *Características:* Dados gerados proceduralmente em 2D com duas classes em formato de luas entrelaçadas. Útil visualização geométrica de fronteiras de decisão.

## 4\. Métricas

Avalie os modelos usando o **F1-Score** médio como métrica principal. Mas mostre também os valores médios não só do F1-Score mas também da **Precisão** e do **Recall** para cada valor do hiperparâmetro. (Aqui, a média refere-se aos valores de cada métrica obtidos nos 5 modelos que a validação cruzada 5-fold produz).

## 5\. Entrega

Será similar ao primeiro projeto: 

* entregar um vídeo gravado explicando o código e demonstrando domínio dele;   
* entregar o próprio código;   
* e algum relatório curto (2 a 3 páginas) que explique os experimentos e apresente os resultados obtidos.

