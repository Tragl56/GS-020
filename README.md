# Blue Horizon: classificação de animais marinhos

Experimento de visão computacional desenvolvido em equipe com Python e TensorFlow/Keras. A versão atual classifica imagens nas **categorias fornecidas pelo dataset**. Ela não identifica o estado de conservação de um animal: os rótulos de ameaça não estão disponíveis na base usada.

## O experimento

- Dados: [Sea Animals Image Dataset — Kaggle](https://www.kaggle.com/datasets/vencerlanz09/sea-animals-image-dataste), organizado em pastas de categorias. Confira a licença e as condições de uso no Kaggle.
- Auditoria: validação com Pillow e SHA-256 para remover cópias exatas e excluir imagens com rótulos conflitantes. Antes da nova divisão, agrupamos também candidatos visualmente semelhantes e tratamos os grupos com rótulos conflitantes.
- Divisão: estratificada por categoria, aproximadamente 70% para treino, 15% para validação e 15% para teste; semente `42`. Cada grupo selecionado contribui com uma única imagem, portanto não aparece em mais de um conjunto.
- Modelo: MobileNetV2 com pesos ImageNet, camadas de extração congeladas e uma camada de saída *softmax* treinada para as categorias disponíveis. As imagens são redimensionadas para 96 × 96 e recebem o pré-processamento da MobileNetV2.
- Seleção: *early stopping* pela perda de validação, com restauração dos melhores pesos. O conjunto de teste é usado somente após o treinamento e seleção pela validação.

## Resultados

### Novo treinamento com agrupamento prévio

Revisamos visualmente os 38 pares candidatos encontrados entre conjuntos na divisão original: 28 pareciam representar a mesma imagem e 10 eram diferentes. O critério adotado usa distância dHash ≤ 3 e diferença média RGB ≤ 20 em miniaturas 64 × 64; os limiares foram escolhidos com base nessa revisão. Também revisamos os 29 pares aceitos que antes estavam no mesmo conjunto. Os 57 vínculos aceitos foram agrupados transitivamente em 55 grupos com mais de uma imagem.

Depois da auditoria original de bytes, excluímos 48 imagens de 24 grupos com rótulos conflitantes e removemos 32 cópias adicionais em grupos de mesmo rótulo, mantendo um representante por grupo. Restaram **13.514 imagens em 23 categorias**: 9.459 para treino, 2.027 para validação e 2.028 para teste. Treinamos novamente a cabeça da MobileNetV2 congelada com semente 42; o treinamento parou após sete épocas e restaurou os pesos da época 4, selecionada pela perda de validação.

| Métrica no novo conjunto de teste | Resultado |
|---|---:|
| Acurácia | 71,35% |
| Acurácia balanceada | 68,81% |
| F1 macro | 68,48% |

Prever sempre a classe mais frequente no treino (`Turtle_Tortoise`) daria 14,05% de acurácia nesse teste. Houve 581 erros; entre os mais frequentes, 15 imagens `Octopus` foram classificadas como `Eel` e 12 `Shrimp` como `Nudibranchs`. Métricas, matriz de confusão, manifesto, grupos e pesos estão em [`results/run-grouped`](results/run-grouped/). A revisão dos 38 pares originais está em [`visual_review.json`](results/run-2026-12-18/analysis/visual_review.json).

O agrupamento não detecta todas as transformações possíveis, como recortes, rotações ou fotos diferentes do mesmo animal. O critério foi escolhido após analisar a divisão anterior, e a nova divisão reutiliza imagens já observadas no experimento anterior: **não é uma avaliação externa nem um teste cego independente**. Os resultados das duas divisões não são diretamente comparáveis. Para medir generalização, são necessários dados novos e independentes, idealmente separados por origem ou indivíduo.

### Experimento original: divisão apenas por arquivo

Execução local em CPU, com TensorFlow 2.22.0, semente 42 e até 15 épocas. Após remover 30 cópias duplicadas e 42 grupos com rótulos conflitantes (87 arquivos), restaram **13.594 arquivos com SHA-256 distintos** em 23 categorias. A divisão foi de 9.515 imagens para treino, 2.039 para validação e 2.040 para teste. Nenhum hash de arquivo idêntico aparece em mais de um conjunto, mas há imagens visualmente quase iguais entre eles. Por isso, os números abaixo são **exploratórios** e podem estar otimistas.

| Métrica no conjunto de teste original | Resultado |
|---|---:|
| Acurácia | 71,91% |
| Acurácia balanceada | 69,02% |
| F1 macro | 68,72% |

O treinamento parou após seis épocas e restaurou os pesos da época 3, que teve a menor perda de validação. O F1 variou entre as categorias: por exemplo, 92,31% em `Turtle_Tortoise` (286 imagens de teste) e 52,55% em `Fish` (74 imagens de teste). O [relatório completo](results/run-2026-12-18/classification_report.json), a [matriz de confusão](results/run-2026-12-18/confusion_matrix.csv) (linhas: classe real; colunas: classe predita; ordem em `classes.json`), o [manifesto de divisão](results/run-2026-12-18/split_manifest.csv), a auditoria e os pesos da cabeça treinada estão disponíveis em [results/run-2026-12-18](results/run-2026-12-18/).

Essas métricas são de uma divisão por imagem e não asseguram generalização para outro conjunto, ambiente ou fonte. Algumas classes representam grupos amplos ou sobrepostos, e é possível que imagens da base tenham aparecido no pré-treinamento ImageNet. As pontuações não foram calibradas.

### Análise de imagens semelhantes

Usando o manifesto original, verificamos o SHA-256 de todos os 13.594 arquivos e calculamos um **dHash de 64 bits** após correção de orientação EXIF e conversão para escala de cinza. Comparamos imagens de conjuntos diferentes com distância de Hamming até 3. O método encontrou **38 pares candidatos**: 18 treino–validação, 16 treino–teste e 4 validação–teste. Ao todo, 19 imagens distintas do teste aparecem em pelo menos um par candidato; 21 pares têm rótulos diferentes. Esses números contam candidatos, não duplicatas confirmadas.

Na inspeção visual de uma amostra há pares quase idênticos entre treino e teste e também imagens distintas que produziram hashes próximos. Alguns pares quase idênticos têm categorias diferentes, como `Fish` e `Puffers`. O dHash pode gerar falsos positivos e deixar de identificar recortes, rotações e outras imagens relacionadas; os 38 pares não representam todos os possíveis casos. A classificação e o eventual agrupamento exigem revisão. O resumo está em [`analysis/similarity_summary.json`](results/run-2026-12-18/analysis/similarity_summary.json); a lista com caminhos é gerada localmente e não contém as imagens.

### Erros, referência e confiança

Na matriz original há **573 erros** em 2.040 imagens. Algumas confusões mais frequentes são:

| Classe real | Classe prevista | Quantidade |
|---|---|---:|
| `Sea Rays` | `Sharks` | 12 |
| `Fish` | `Corals` | 11 |
| `Nudibranchs` | `Shrimp` | 11 |
| `Sharks` | `Whale` | 10 |
| `Dolphin` | `Sharks` | 10 |

Por exemplo, o recall de `Sea Rays` foi 44,16% em 77 imagens e o de `Fish` foi 48,65% em 74. A classe mais frequente no treino foi `Turtle_Tortoise`; prever sempre essa classe daria **14,02% de acurácia** no mesmo teste, uma referência simples que não mede desempenho por classe.

Reexecutamos os pesos salvos nas imagens de teste, reproduzindo exatamente a matriz de confusão registrada. A confiança média da classe mais provável foi **75,65%**, para uma acurácia de **71,91%**. O erro de calibração esperado (ECE) top-label com dez faixas iguais foi **3,76 pontos percentuais**; o Brier multiclasse foi **0,3824**, calculado como soma dos erros quadráticos nas 23 classes por imagem. Essas estatísticas descrevem apenas essa divisão: o ECE depende das faixas e não garante calibração, especialmente por classe. Nenhum ajuste de calibração foi realizado. Os detalhes das faixas estão em [`analysis/confidence_summary.json`](results/run-2026-12-18/analysis/confidence_summary.json).

## Reproduzir

Requisitos: Python 3.12, acesso à internet para baixar pesos ImageNet e dados, e memória e tempo de processamento suficientes. Os dados não estão incluídos no repositório.

1. Baixe e descompacte a base do Kaggle. Não inclua credenciais `kaggle.json` no repositório. Use o diretório que contém diretamente uma pasta por categoria:

   ```text
   sea-animals-data/
   ├── Clams/
   ├── Corals/
   └── ...
   ```

2. No diretório do projeto, crie um ambiente virtual e instale as dependências:

   ```bash
   python -m venv .venv
   # Linux/macOS: source .venv/bin/activate
   # Windows PowerShell: .venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

3. Treine e avalie. Ajuste os caminhos para sua instalação:

   ```bash
   python train.py --data /caminho/sea-animals-data --output outputs/run --group-near --epochs 15 --batch-size 32
   ```

4. Para classificar uma imagem com os pesos gerados:

   ```bash
   python predict.py /caminho/imagem.jpg --artifacts results/run-grouped
   ```

O comando de predição usa a cabeça treinada, as classes registradas e os pesos públicos ImageNet da MobileNetV2. As porcentagens são saídas do modelo, sem garantia de calibração; não determinam risco de extinção.

Para reproduzir as análises adicionais, use a mesma base e os artefatos registrados:

```bash
python analyze.py --data /caminho/sea-animals-data --output outputs/analysis
python analyze_probabilities.py --data /caminho/sea-animals-data --output outputs/analysis
```

O primeiro comando valida os hashes e gera candidatos em `candidate_pairs.csv`; sem `--data`, resume apenas a matriz de confusão. O segundo recalcula as probabilidades, confere a matriz registrada e gera as métricas de confiança. Ele requer os pesos ImageNet da MobileNetV2, baixados automaticamente caso não estejam em cache.

## Arquivos e saídas

- [`train.py`](train.py): auditoria, separação, extração de características, treinamento e avaliação.
- [`group_images.py`](group_images.py): agrupa candidatos por similaridade antes da divisão e registra os grupos e exclusões.
- [`predict.py`](predict.py): exemplo de inferência com a cabeça salva e as classes registradas.
- [`analyze.py`](analyze.py) e [`analyze_probabilities.py`](analyze_probabilities.py): auditoria de semelhança, resumo de erros e análise de confiança.
- [`Projeto.ipynb`](Projeto.ipynb): interface para executar o novo pipeline em ambiente Jupyter/Colab.
- [`test_data.py`](test_data.py) e [`test_analysis.py`](test_analysis.py): testes da divisão, da auditoria e do resumo; execute `python -m unittest -v test_data test_analysis`.
- [`archive/Projeto-original.ipynb`](archive/Projeto-original.ipynb): experimento anterior preservado para consulta histórica. Seus resultados não são válidos como avaliação independente.
- [`results/run-2026-12-18/`](results/run-2026-12-18/): resultados registrados e cabeça treinada para o experimento documentado.
- [`results/run-grouped/`](results/run-grouped/): novos grupos, divisão, métricas e cabeça treinada.
- `outputs/run/`: artefatos locais, incluindo a cabeça treinada, classes, histórico, auditoria, manifesto de divisão, métricas, relatório por classe e matriz de confusão. A pasta é ignorada pelo Git para evitar versionar dados ou arquivos gerados acidentalmente.

## Limitações e próximos passos

Investigar duplicatas não detectadas por dHash, revisar a qualidade das categorias e separar por fonte, local ou indivíduo quando houver metadados. Avaliar em um conjunto externo independente e reservar sua utilização para depois da escolha do modelo. Uma tarefa de conservação exigiria rótulos de ameaça confiáveis, documentados e atualizados, além de validação apropriada — eles não foram inferidos neste projeto.

## Equipe

Enrico do Nascimento Ferreira Galdino · Eduardo Ferreira Silva de Jesus · Leonardo Matheus Mariano Guedes da Silva · Luiz Felipe dos Santos Tragl · Pedro Henrique Chersoni Lins
