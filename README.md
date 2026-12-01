# Projeto de detecção e análise de pluma

Fluxo: vídeo → quadros → anotação → YOLO → SAM → atributos → rastreamento → ERA5 → comparação.

## Instalação
`pip install -r requirements.txt` (YOLO/SAM pedem torch; use GPU se possível, ou o Google Colab).
Pesos do SAM (vit_b): baixe `sam_vit_b_01ec64.pth` do repositório oficial segment-anything.
ERA5: crie conta no Climate Data Store e configure `~/.cdsapirc` com sua chave.

## Passo a passo
1. **Documente o vídeo**: copie `metadados_video_modelo.json` e preencha (UTC, coordenadas, azimute da câmera, posição da fonte em px). Guarde o original intacto.
2. **Extraia quadros por sequência**: `python dividir_dataset.py extrair video.mp4 seq01 --cada 5`
   (grave também vídeos/trechos com estruturas parecidas que NÃO são pluma: nuvem, neblina, vapor).
3. **Anote** os quadros (CVAT, Roboflow ou Label Studio), classe única `pluma`, exportando em formato YOLO (.txt) na pasta da sequência.
4. **Divida por sequência**: `python dividir_dataset.py dividir dados` (gera `dataset/` e `data.yaml`).
5. **Treine**: `python pipeline_pluma.py treinar --data dataset/data.yaml`
6. **Analise o vídeo de teste**: `python pipeline_pluma.py analisar video_teste.mp4` → `atributos.csv` + `mascaras/` (REVISE as máscaras).
7. **ERA5**: `python pipeline_pluma.py era5 --lat .. --lon .. --dia AAAA-MM-DD`
8. **Compare**: `python pipeline_pluma.py comparar atributos.csv era5.nc --fonte x,y --az-cam AZ --lat .. --lon .. --t0 AAAA-MM-DDThh:mm:ssZ`

## Validação do código (dados sintéticos)
`python validar.py` gera `resultados_validacao.json` e `figuras/`. Testa atributos, rastreamento, lacunas, direção x vento e interpolação ERA5 contra uma verdade conhecida. **Não são resultados do seu vídeo.**

## Convenções importantes
- ERA5: u = para leste, v = para norte; direção "para onde sopra" = atan2(u, v).
- Imagem: x para a direita, y para baixo. Ângulos de imagem em graus, anti-horário a partir de +x, y para cima.
- `--az-cam` = azimute (a partir do Norte) para onde a câmera aponta. A imagem só enxerga o vento **lateral**; vento ao longo da visada é invisível.
- Atributos são aparentes (px). Sem calibração da câmera, não converta para metros nem m/s.
- Lacunas sem detecção não são interpoladas.

## Arquivos
`plumalib.py` (funções testadas) · `pipeline_pluma.py` (CLI) · `dividir_dataset.py` · `sintetico.py` · `validar.py` · `metadados_video_modelo.json`
