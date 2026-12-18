# Blue Horizon

Experimento de visão computacional desenvolvido em equipe para explorar a classificação de imagens de animais marinhos com redes neurais convolucionais (CNNs), Python e TensorFlow/Keras. A proposta original era investigar a classificação de espécies por risco de extinção.

> **Estado do projeto: experimento exploratório, ainda sem resultado validado.** A execução registrada no notebook apresenta problemas nos rótulos e na separação dos dados. As métricas abaixo servem para diagnosticar o experimento e não comprovam capacidade de identificar espécies ameaçadas. O modelo não deve ser usado para decisões de conservação.

## O que há no repositório

- [`Projeto.ipynb`](Projeto.ipynb): download e carregamento de imagens, definição e treinamento da CNN, função de predição e código para gráficos de perda e acurácia.
- Dados de origem: [Sea Animals Image Dataset, de vencerlanz09, no Kaggle](https://www.kaggle.com/datasets/vencerlanz09/sea-animals-image-dataste). Verifique no Kaggle as condições de uso da base.
- Ferramentas usadas no notebook: Python, TensorFlow/Keras, NumPy, Matplotlib e Kaggle CLI.

## Abordagem implementada

1. O notebook baixa e extrai o dataset do Kaggle.
2. Os geradores redimensionam as imagens para **150 × 150 pixels**, aplicam reescala de pixels por `1/255` e usam lotes de 20 imagens.
3. A CNN tem três camadas convolucionais (32, 64 e 128 filtros), cada uma seguida de pooling, uma camada densa de 512 neurônios e uma saída sigmoide.
4. A configuração usa otimizador Adam, perda `binary_crossentropy`, métrica de acurácia e treinamento configurado para cinco épocas.

A implementação atual **não aplica aumento de dados, early stopping nem checkpoints**, apesar de o README anterior mencioná-los. A função de predição usa limiar 0,5, mas seus rótulos textuais de extinção não têm um mapeamento demonstrado para as classes da base.

## Métricas registradas no notebook

Os valores a seguir foram transcritos das saídas já armazenadas na célula de treinamento. **Não representam uma avaliação independente nem um modelo confiável:**

| Época | Acurácia de treino | Acurácia informada como validação | Perda de treino | Perda informada como validação |
|---|---:|---:|---:|---:|
| 1 | 3,01% | 3,50% | -2.809.639.936 | -21.680.320.512 |
| 2 | 3,10% | 3,80% | -552.766.865.408 | -2.144.953.958.400 |
| 3 | 3,40% | 4,40% | -10.634.758.455.296 | -25.999.739.715.584 |
| 4 | 3,60% | 3,50% | -70.431.943.950.336 | -131.905.525.645.312 |
| 5 | 3,45% | 2,20% | -286.557.265.199.104 | -494.735.470.886.912 |

### Por que esses números não validam o modelo

- **Não há separação independente:** os dois geradores apontam para `/content/dataset`, sem `validation_split` ou diretórios distintos. A chamada rotulada como validação, portanto, não comprova generalização.
- **Os rótulos precisam ser verificados:** `flow_from_directory(..., class_mode='binary')` usa índices das pastas, enquanto a saída sigmoide e a perda binária exigem rótulos 0 e 1. A execução registrou perdas negativas de grande magnitude — incompatíveis com uma entropia cruzada binária válida com rótulos binários. Uma possível causa é o uso de mais de duas pastas de classes; é necessário inspecionar `class_indices` e os rótulos reais para confirmá-la.
- **Classe de animal não é estado de conservação:** o repositório não documenta uma fonte de rótulos de risco nem uma associação verificada entre espécies e categorias de conservação. Identificar uma espécie por imagem não determina, por si só, seu status de ameaça.
- **Sem avaliação final reproduzível:** não há matriz de confusão, métricas por classe, conjunto de teste independente ou pesos treinados versionados. As saídas de criação dos geradores não estão salvas, então a quantidade de imagens e a distribuição das classes não podem ser confirmadas pelo notebook disponível.

## Como examinar o experimento

O notebook foi escrito para um ambiente do tipo Google Colab, com comandos de shell e caminhos `/content`. Para reproduzir o fluxo existente:

1. Abra [`Projeto.ipynb`](Projeto.ipynb) no Google Colab ou em um ambiente Jupyter compatível e instale as dependências indicadas na primeira célula.
2. Configure a autenticação do Kaggle conforme as instruções oficiais da plataforma. **Não coloque `kaggle.json` nem credenciais no repositório.** O notebook procura esse arquivo no diretório de trabalho.
3. Execute a célula de download, verifique o conteúdo extraído e ajuste os caminhos locais antes de criar os geradores. O notebook usa `/content/dataset` para ambos.
4. Antes de treinar, inspecione as pastas, `train_generator.class_indices`, `train_generator.samples` e as classes reais. Corrija a tarefa e a divisão dos dados conforme abaixo.

O notebook existente contém apenas uma execução histórica salva; não foi retreinado para produzir as métricas acima. A função de predição depende do arquivo `/content/marine_life_model.h5` gerado por uma execução local e de um caminho de imagem que deve ser substituído.

## Próximos passos para uma avaliação válida

- Definir a tarefa e os rótulos: para classificação de espécies, usar saída e função de perda adequadas ao número de espécies; para estado de ameaça, obter rótulos de conservação verificáveis e documentar sua origem e data.
- Dividir os dados em conjuntos independentes de treino, validação e teste, evitando imagens duplicadas ou relacionadas entre conjuntos; documentar quantidade de imagens, classes e distribuição.
- Comparar com uma linha de base e relatar precisão, recall, F1 e matriz de confusão por classe, além de acurácia, perdas e incertezas quando apropriado.
- Registrar versões de dependências, semente aleatória, configuração de treinamento, resultados e instruções reproduzíveis; incluir exemplos e limitações do uso pretendido.
- Testar aumento de dados e early stopping apenas depois de corrigir os rótulos e a divisão dos dados, documentando os efeitos observados.

## Equipe

- Enrico do Nascimento Ferreira Galdino
- Eduardo Ferreira Silva de Jesus
- Leonardo Matheus Mariano Guedes da Silva
- Luiz Felipe dos Santos Tragl
- Pedro Henrique Chersoni Lins
