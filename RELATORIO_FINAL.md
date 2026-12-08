# Projeto de detecção e análise de pluma
## Relatório final — aplicação observacional e limitações
Universidade Federal de São Paulo (UNIFESP) — Modelagem Computacional — Profa. Raquel Lobosco

Victor Santana Figueira · Gustavo Ryuichi Nakamura · Rodrigo Ezequiel Silva dos Anjos

## 1. Objetivo e escopo
O projeto investiga a identificação e descrição espaço-temporal de uma pluma visível em vídeo por visão computacional. O fluxo original prevê YOLO, SAM, atributos geométricos e integração ERA5. A etapa observacional utiliza o vídeo fornecido de uma exalação humana de vapor/aerossol; foram aplicadas segmentação clássica, YOLO11n e SAM ViT-B, com referência manual aproximada. O vapor de água em fase gasosa é invisível; a região observável corresponde à fase dispersa que espalha luz, cuja composição não foi medida.

## 2. Dados e metodologia
O vídeo H.264 contém 642 quadros, dura 21,38 s, tem taxa média de 30,028 fps e resolução orientada de 576 × 1024 px. Foi amostrado a cada 30 quadros entre os índices 90 e 630, totalizando 19 observações. Os polígonos foram traçados por inspeção visual, sem segunda anotação independente. Quatro quadros foram classificados sem pluma visível, 13 com pluma e dois como incertos. A fonte desloca-se na imagem e a câmera não está fixa. A gravação ocorreu na UNIFESP, unidade Parque Tecnológico, São José dos Campos, em ambiente aberto, em 7/12/2026 às 20h30 locais (23h30 UTC), com direção nominal da câmera para o norte (0°). A unidade Parque Tecnológico foi confirmada pelo grupo; as coordenadas aproximadas adotadas são −23,16375° de latitude e −45,79353° de longitude (OpenStreetMap way 495237632). A posição exata da câmera não foi aferida.

O baseline automático usa o quadro 120 como fundo, ORB e correspondência de descritores, estima transformação afim parcial por RANSAC e alinha o fundo a cada quadro. Em escala de cinza, aplica suavização gaussiana 15 × 15 à diferença positiva e limiar de 12 níveis, região de interesse e operações morfológicas (abertura 9 × 9 e fechamento 21 × 21), suprime pixels avermelhados e componentes menores que 1.000 px². Uma máscara com pelo menos 3.000 px² é considerada positiva. Trata-se de parâmetros exploratórios escolhidos para esta gravação. A comparação com os polígonos é descritiva, sem dados independentes.

De cada máscara foram calculados área em pixels quadrados, caixa envolvente, razão largura/altura, centroide, fração da imagem e eixo principal por autovetor da matriz de covariância dos pixels. O eixo é axial (0–180°), não um vetor de vento. As diferenças entre centroides são calculadas somente entre amostras positivas adjacentes (~1 s), sem interpolar quadros incertos ou ausentes; não são velocidades físicas. A referência manual permanece no sistema de coordenadas de cada imagem, portanto o movimento da câmera pode contaminar a trajetória.

## 3. Validação sintética anterior
Os resultados do relatório parcial de 1/12/2026 são preservados como teste de código, sem confundir com a filmagem real.

| Cenário | IoU | Erro de área (%) | Erro centroide (px) | Erro eixo (°) |
|---|---:|---:|---:|---:|
| Direita | 0,76 | −21,6 | 6,2 | 0,6 |
| Esquerda | 0,75 | −23,7 | 4,4 | 0,5 |
| Ao longo da visada | 0,82 | −15,7 | 2,4 | 2,0 |

A taxa de detecção sintética foi 100% nos três cenários. O teste de interpolação recuperou u10 = 3,5 m/s, v10 = −1,0 m/s e T2m = 22 °C em arquivo sintético. A validação também revelou sensibilidade a contraste e ruído. Esses valores não são resultados do ERA5 real ou de YOLO/SAM.

## 4. Resultados observacionais

| Indicador | Valor |
|---|---:|
| Quadros amostrados | 19 |
| Visíveis / ausentes / incertos | 13 / 4 / 2 |
| Primeiro / último positivo amostrado | 5,99 / 17,98 s |
| Área mínima positiva | 13.472 px² |
| Área mediana positiva | 142.152 px² |
| Área máxima | 215.693 px² |
| Instante de área máxima | 15,99 s (q480) |
| Fração máxima da imagem | 36,57% |
| Intervalo do centroide x | 70,1–294,6 px |
| Intervalo do centroide y | 131,8–505,6 px |
| Intervalo da orientação axial | 74,5–173,6° |

A pluma aparece junto à boca, cresce e se desloca para cima e à direita da imagem, espalhando-se na região superior. Após cerca de 18 s seus limites ficam difusos; os quadros próximos de 19 e 20 s foram classificados como incertos. A saída do campo de visão e a redução de contraste impedem determinar a extensão total e o momento exato de dissipação física.

![Máscaras manuais aproximadas](resultados_video/segmentacao.png)

![Séries temporais](resultados_video/series_temporais.png)

### 4.1 Segmentação automática exploratória
O registro foi aceito em 19/19 quadros. Nos 13 positivos de referência, o IoU médio foi 0,730 (mediana 0,735) e o erro médio assinado de área foi −4,55%. O algoritmo marcou os 13 positivos e nenhum dos 4 negativos; q120 é o próprio fundo de referência, e os 2 incertos foram excluídos. Esses números não representam precisão/recall de YOLO, nem desempenho em teste independente. As máscaras automáticas perdem regiões sem correspondência no fundo e podem capturar reflexos, luminárias ou alterações de perspectiva.

![Baseline automático](resultados_video/baseline_segmentacao.png)

## 5. Redes neurais: execução e avaliação interna

O notebook foi executado pelo grupo no Google Colab, em CUDA. O arquivo de configuração registra YOLO11n pré-treinado, 50 épocas (confirmadas em treino/results.csv), imgsz 640, batch 4, semente 42, Ultralytics 8.4.230 e PyTorch 2.14.1+cu130. O SAM ViT-B foi usado em inferência, sem treinamento adicional. O dataset possui 9 quadros de treino (6 positivos e 3 negativos) e 5 de validação interna (4 positivos e 1 negativo), separados por blocos temporais; três positivos intermediários foram reservados como intervalo e dois quadros incertos excluídos. Não há teste independente por sequência.

| Métrica do YOLO (best.pt, validação interna) | Valor |
|---|---:|
| Precisão | 0,002667 |
| Revocação | 1,0000 |
| mAP@50 | 0,003145 |
| mAP@50–95 | 0,001130 |
| Falsos positivos por quadro negativo (conf. 0,25) | 1/1 |

A revocação da avaliação de caixas não implica detecção adequada no limiar operacional de 0,25; as métricas são obtidas por protocolos distintos. O mAP e a precisão muito baixos evidenciam falha de localização e excesso de predições. No quadro 480, a caixa selecionada contém uma região pequena no fundo, em vez de abranger a pluma. A amostra reduzida, o baixo contraste, os contornos difusos e o fundo complexo são limitações plausíveis, mas não foram isoladas experimentalmente. Não se conclui que YOLO seja inadequado em geral.

| Método (4 positivos da validação interna) | IoU médio |
|---|---:|
| YOLO + SAM (caixa predita de maior confiança) | 0,007092 |
| SAM com caixa derivada da máscara manual | 0,737068 |
| Segmentação clássica | 0,718760 |

O SAM assistido apresenta ganho descritivo de 1,83 ponto percentual sobre o baseline no mesmo subconjunto. A caixa manual utiliza informação da referência, por isso esse método não é uma avaliação de detecção automática. O baseline foi ajustado nesta mesma gravação. Não há evidência de superioridade generalizável nem significância estatística. Os IoUs por quadro estão em redes_resultados/comparacao_redes.csv; a média exclui o negativo e os quadros incertos.

![Comparação por quadro](redes_resultados/comparacao_redes.png)

![Curvas de treinamento](redes_resultados/treino/results.png)

## 6. Ampliação de resolução

Foi realizado teste pareado nos 13 quadros com pluma visível e 4 negativos conhecidos, mantendo o registro geométrico nativo, escalando os parâmetros espaciais e reamostrando as máscaras para a grade original antes da avaliação. Os dois quadros incertos foram excluídos.

| Método | IoU médio (positivos) | Erro médio assinado de área | Falsos positivos (negativos) |
|---|---:|---:|---:|
| Nativo | 0,73002 | −4,55% | 0/4 |
| Bicúbica 2× | 0,73232 | −3,93% | 0/4 |
| Lanczos 2× | 0,73233 | −3,94% | 0/4 |

O ganho observado de cerca de 0,23 ponto percentual de IoU é pequeno perante as incertezas da referência manual e não permite concluir benefício relevante. O teste avalia interpolação convencional, não super-resolução neural; não há imagem de alta resolução de referência. A comparação é descritiva, na mesma sequência.

![Comparação pareada de ampliação](resultados_video/ampliacao.png)

## 7. Discussão física e ERA5
A comparação entre a orientação e o deslocamento aparente da pluma e o vento de superfície do ERA5 possui pouco significado físico neste experimento, uma vez que se trata de uma exalação de vapor/aerossol em pequena escala. O impulso inicial do jato expiratório, o entranhamento do ar ambiente, a mistura turbulenta, a eventual flutuabilidade e o microambiente podem controlar a evolução observada. O vento atmosférico regional pode influenciar a dispersão posterior, mas não representa diretamente o campo de velocidades próximo à fonte. O ERA5 fornece componentes do vento a 10 m em uma grade distribuída de 0,25° e frequência horária, incompatíveis com a escala espacial e temporal da exalação. A projeção bidimensional, a câmera móvel e a ausência de calibração também limitam inferências quantitativas.

A gravação foi realizada em ambiente aberto na UNIFESP, campus São José dos Campos, unidade Parque Tecnológico, em 7/12/2026 às 20h30 locais (23h30 UTC, UTC−3), com câmera apontada nominalmente para o norte (azimute 0°), segundo os metadados informados pelo grupo. A unidade Parque Tecnológico foi confirmada pelo grupo. Adotam-se as coordenadas aproximadas do edifício universitário (−23,16375°, −45,79353°), a partir do OpenStreetMap (way 495237632); a posição exata da câmera e a incerteza métrica não foram aferidas. O ERA5T apresenta atraso típico de cerca de cinco dias; na data de elaboração (7/12/2026), a reanálise correspondente ainda não estava disponível no prazo normal de publicação, sendo esperada por volta de 12/12/2026, sem garantia. Para a interpolação temporal são necessárias as horas 23 UTC de 7/12 e 00 UTC de 8/12; ambas devem estar disponíveis. Nenhum valor real de vento foi calculado. Mesmo após a obtenção, a comparação será apenas contextual, devido à escala da exalação, à câmera móvel e à ausência de medições locais. A rotina original de interpolação e decomposição do vento continua pertinente como teste computacional e para estudos futuros de plumas atmosféricas em escala apropriada. Mesmo com metadados completos, o ERA5 seria apenas contexto meteorológico, não validação física direta deste vídeo.

## 8. Limitações
O processamento demonstrou a viabilidade de medir atributos aparentes da pluma e aplicar uma segmentação automática simples com compensação parcial do movimento da câmera. O resultado é uma prova de conceito observacional, não uma avaliação de generalização. Há uma única sequência, iluminação noturna, contornos difusos, fonte móvel e cortes nas bordas da imagem. Não há máscaras independentes nem calibração espacial. O YOLO e o SAM foram executados no Colab; o detector apresentou baixo desempenho, enquanto o SAM assistido apresentou boa sobreposição descritiva. A ampliação convencional foi testada, mas a super-resolução neural não foi avaliada. O experimento original com vídeo gerado por IA permanece sem resultados quantitativos documentados no relatório parcial.

Para uma validação completa, são necessárias novas sequências independentes, revisão independente das máscaras, novo treinamento e avaliação YOLO/SAM em vídeos distintos e, se pertinente, avaliação de super-resolução neural. Para investigar vento, preferir pluma atmosférica adequada e medições locais sincronizadas, com câmera calibrada. O código e os resultados desta aplicação são reproduzíveis com os scripts e notebook incluídos.

## 9. Síntese final

A análise temporal e os atributos aparentes foram obtidos; o detector foi treinado, mas não demonstrou identificação confiável. A segmentação clássica e o SAM assistido permitem descrever a pluma neste vídeo. A ampliação convencional não trouxe benefício relevante. A comparação com ERA5 tem pouco significado físico por se tratar de uma simples exalação de vapor/aerossol em pequena escala e ainda não foi realizada numericamente devido à latência de publicação dos dados. O trabalho constitui prova de conceito com resultados positivos e negativos documentados. Permanecem como limitações a ausência de sequências independentes, calibração, medição local de vento e validação meteorológica real.

## Referências
- Relatório parcial do grupo, 1 de dezembro de 2026, seções 1–12.
- Repositório: https://github.com/vsantanafigueira-data/modelagem-computacional
- Copernicus Climate Change Service / ECMWF. ERA5 hourly time-series data on single levels from 1940 to present — Product User Guide. https://confluence.ecmwf.int/pages/viewpage.action?pageId=662510445

Referências adicionais: ECMWF, documentação ERA5: https://confluence.ecmwf.int/spaces/CKB/pages/76414402/ERA5%2Bdata%2Bdocumentation; UNIFESP — Observatório ICT: https://observatorioict.unifesp.br/contato; OpenStreetMap: https://www.openstreetmap.org/way/495237632.
