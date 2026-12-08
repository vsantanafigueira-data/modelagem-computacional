# Detecção e análise de pluma — aplicação ao vídeo observado

Complemento ao projeto [modelagem-computacional](https://github.com/vsantanafigueira-data/modelagem-computacional). UNIFESP — Modelagem Computacional, Profa. Raquel Lobosco. Victor Santana Figueira, Gustavo Ryuichi Nakamura e Rodrigo Ezequiel Silva dos Anjos.

## Reprodução

Preserve os arquivos originais do repositório. Copie os arquivos deste pacote para a raiz. Coloque o vídeo fornecido `fumacinha.mp4` na raiz local (não é necessário publicá-lo). Use Python 3 e instale `numpy pandas opencv-python matplotlib` ou as dependências originais do projeto.

```bash
python analisar_video_real.py fumacinha.mp4
python baseline_video.py fumacinha.mp4
```

O primeiro script reproduz máscaras de referência poligonais, rótulos de caixas YOLO e atributos; o segundo executa o baseline automático com registro de fundo. Ambos trabalham nos 19 quadros selecionados (não em todos os 642 quadros). Os 2 quadros incertos não entram na avaliação. As imagens das anotações e os gráficos estão em `resultados_video/`. Para reproduzir a validação sintética original, mantenha `validar.py` e seus arquivos; execute `python validar.py` conforme README original.

## Resultados

- 642 quadros, 21,38 s, 576 × 1024 px após orientação de exibição, aproximadamente 30 fps.
- 19 quadros amostrados a cada 30 quadros, entre q90 e q630: 13 visíveis, 4 ausentes, 2 incertos.
- Área manual máxima: 215.693 px² no quadro 480 (~15,99 s); 36,57% da imagem.
- Baseline automático: registro válido em 19/19; IoU médio 0,730 nos 13 quadros positivos; erro médio assinado de área −4,55%; 13/13 positivos e 0/4 falsos positivos nos negativos conhecidos. A referência é aproximada, e o quadro 120 é usado como fundo: números descritivos, não métricas de generalização.
- YOLO/SAM executados no Colab; super-resolução neural não avaliada. Uma única sequência impede treino/validação/teste independentes. Rótulos YOLO são candidatos a revisão, não um conjunto de teste.

## ERA5

A comparação com o vento de superfície a 10 m possui pouco significado físico neste experimento: a pluma resulta de exalação de vapor/aerossol por uma pessoa, com impulso inicial, possível flutuabilidade e mistura turbulenta local. A reanálise horária em grade de 0,25° não resolve essa escala nem o efeito das construções; o vento regional pode influenciar a dispersão posterior, mas não deve ser tomado como validação quantitativa do jato exalado. A gravação foi realizada em ambiente aberto na UNIFESP, campus São José dos Campos, unidade Parque Tecnológico, em 7/12/2026 às 20h30 locais (23h30 UTC, UTC−3), com câmera apontada nominalmente para o norte (azimute 0°), segundo os metadados informados pelo grupo. A unidade Parque Tecnológico foi confirmada pelo grupo. Adotam-se as coordenadas aproximadas do edifício universitário (−23,16375°, −45,79353°), a partir do OpenStreetMap (way 495237632); a posição exata da câmera e a incerteza métrica não foram aferidas. O ERA5T apresenta atraso típico de cerca de cinco dias; na data de elaboração (7/12/2026), a reanálise correspondente ainda não estava disponível no prazo normal de publicação, sendo esperada por volta de 12/12/2026, sem garantia. Para a interpolação temporal são necessárias as horas 23 UTC de 7/12 e 00 UTC de 8/12; ambas devem estar disponíveis. Nenhum valor real de vento foi calculado. Mesmo após a obtenção, a comparação será apenas contextual, devido à escala da exalação, à câmera móvel e à ausência de medições locais. Os valores do ERA5 sintético permanecem exclusivamente como teste de código. Ver [documentação ECMWF](https://confluence.ecmwf.int/pages/viewpage.action?pageId=662510445).

## Arquivos

- `anotacoes_video.json`: polígonos e estados por quadro.
- `analisar_video_real.py`: atributos, máscaras de referência e gráficos.
- `baseline_video.py`: algoritmo automático de referência; parâmetros exploratórios.
- `metadados_fumacinha.json`: dados técnicos verificáveis e campos desconhecidos.
- `resultados_video/`: CSVs, JSONs, gráficos, máscaras e rótulos.
- `RELATORIO_FINAL.md`: relatório consolidado, com limites explícitos.

O vídeo contém uma pessoa identificável; confirme autorização antes de tornar o vídeo ou imagens públicas. Não inclua o vídeo ou imagens derivadas no commit se essa autorização não estiver confirmada.

## Etapa complementar: ampliação e redes neurais

`python testar_ampliacao.py fumacinha.mp4` executa a comparação pareada da resolução nativa com interpolação bicúbica e Lanczos 2×. As máscaras são devolvidas à grade original; os parâmetros espaciais são escalados. IoU médio: 0,73002 (nativa), 0,73232 (bicúbica), 0,73233 (Lanczos). Diferença de aproximadamente 0,23 ponto percentual, insuficiente para demonstrar ganho relevante. Trata-se de ampliação convencional, não super-resolução aprendida; não há referência de alta resolução.

`Executar_YOLO_SAM.ipynb` prepara treinamento exploratório YOLO11n e segmentação SAM ViT-B no Colab (GPU recomendada). Envie este ZIP e o vídeo; execute as células. O script `redes_pluma.py` foi compilado e a preparação de dados executada: treino 9 quadros (6 positivos), validação interna 5 (4 positivos), 3 positivos excluídos como intervalo temporal e 2 incertos excluídos. **Não é divisão independente por sequência**: não use as métricas como evidência de generalização. Para avaliação independente, grave ao menos três sequências e separe por vídeo (treino, validação, teste); idealmente várias em cada grupo, com negativos. O grupo executou o notebook no Colab (CUDA, 50 épocas). Resultados originais em `redes_resultados/`: precisão 0,002667, recall 1,0, mAP50 0,003145, mAP50–95 0,001130. IoU nos quatro positivos da validação: YOLO+SAM 0,007092; SAM com caixa manual 0,737068; baseline 0,718760. O YOLO não demonstrou localização confiável. SAM assistido não é detecção automática. O checkpoint selecionado `redes_resultados/treino/weights/best.pt`, as curvas e a tabela por quadro estão preservados.

`era5_contexto.py` recebe um NetCDF real do CDS, latitude, longitude e início com fuso explícito; calcula u10, v10, temperatura e direção no instante central do vídeo, opcionalmente componente lateral via azimute. Não foi executado com ERA5 real: aguarda-se a disponibilidade da reanálise e o download autenticado no CDS. A interpretação é somente meteorológica contextual.

### Download e comparação ERA5 (quando disponível)

Configure a conta CDS e `~/.cdsapirc`, instale `cdsapi xarray netCDF4` e execute, usando as coordenadas aproximadas do edifício universitário:

```bash
python baixar_era5_gravacao.py --lat -23.16375 --lon -45.79353
python era5_contexto.py era5_gravacao.nc --lat -23.16375 --lon -45.79353 --t0 2026-12-07T23:30:00Z --az-cam 0
```

O download solicita 23 UTC de 7/12 e 00 UTC de 8/12 (a virada de dia é necessária para interpolar o instante central). A rotina não foi executada contra o CDS; requer credenciais e disponibilidade dos dois horários. Referência: https://confluence.ecmwf.int/spaces/CKB/pages/76414402/ERA5%2Bdata%2Bdocumentation

Referências geográficas: [UNIFESP — Observatório ICT](https://observatorioict.unifesp.br/contato); [OpenStreetMap — edifício universitário](https://www.openstreetmap.org/way/495237632); [coordenadas do edifício](https://mapcarta.com/pt/W495237632).

## Publicação
Este pacote é privado para revisão e reprodução. Não publique imagens identificáveis, vídeo ou pesos sem verificar a autorização correspondente. O código e as métricas agregadas podem ser adicionados separadamente ao GitHub; mantenha os arquivos originais.
