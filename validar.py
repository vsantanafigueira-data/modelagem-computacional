"""Valida atributos, rastreamento, lacunas, direção x vento e ERA5 com dados sintéticos (verdade conhecida)."""
import json, time
import numpy as np, pandas as pd, cv2
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from plumalib import *
from sintetico import gerar

FPS = 10.0


def segmentar(frame, ref, limiar=8):
    d = cv2.GaussianBlur(cv2.absdiff(frame, ref), (0, 0), 2)
    m = (d > limiar).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n <= 1:
        return np.zeros(m.shape, bool)
    return lab == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])


def analisar(frames, inicio):
    ref = np.median(frames[:inicio], axis=0).astype(np.uint8)
    L, M = [], []
    for i, f in enumerate(frames):
        m = segmentar(f, ref); M.append(m)
        a = atributos(m)
        L.append(dict(quadro=i, t_s=i / FPS, detectou=a is not None, **(a or {})))
    return pd.DataFrame(L), np.array(M)


def metricas(df, M, GT, info, desenvolvido=30):
    i0 = info["inicio"] + desenvolvido
    r = []
    for i in range(i0, len(df)):
        g = atributos(GT[i])
        if g is None or not df.at[i, "detectou"]:
            continue
        r.append(dict(iou=iou(M[i], GT[i]), err_area=(df.at[i, "area_px"] - g["area_px"]) / g["area_px"],
                      err_cent=np.hypot(df.at[i, "cx"] - g["cx"], df.at[i, "cy"] - g["cy"]),
                      err_eixo=abs(dif_angular(df.at[i, "orientacao_deg"] * 2, info["eixo_verdade_deg"] * 2)) / 2))
    r = pd.DataFrame(r)
    det = df.loc[info["inicio"] + 5:, "detectou"].mean()
    return dict(iou_medio=r.iou.mean(), iou_dp=r.iou.std(), erro_area_medio_pct=100 * r.err_area.mean(),
                erro_area_abs_pct=100 * r.err_area.abs().mean(), erro_centroide_px=r.err_cent.mean(),
                erro_eixo_deg=r.err_eixo.mean(), taxa_deteccao=det)


R, t0 = {}, time.time()
cen = {"S1_direita": dict(vx=3.0, rise=0.8, b=80), "S2_esquerda": dict(vx=-3.0, rise=0.8, b=280),
       "S3_ao_longo_visada": dict(vx=0.4, rise=1.0, b=5)}
dados = {}
for nome, c in cen.items():
    fr, GT, info = gerar(vx=c["vx"], rise=c["rise"], seed=1, fonte=(560, 300) if c["vx"] < 0 else (80, 300))
    if nome == "S1_direita":   # testa o caminho de leitura de vídeo (compressão mp4)
        w = cv2.VideoWriter("exemplos/video_sintetico_S1.mp4", cv2.VideoWriter_fourcc(*"mp4v"), FPS, (fr.shape[2], fr.shape[1]))
        for f in fr: w.write(cv2.cvtColor(f, cv2.COLOR_GRAY2BGR))
        w.release()
        cap, fr2 = cv2.VideoCapture("exemplos/video_sintetico_S1.mp4"), []
        while True:
            ok, q = cap.read()
            if not ok: break
            fr2.append(cv2.cvtColor(q, cv2.COLOR_BGR2GRAY))
        fr = np.array(fr2)
    df, M = analisar(fr, info["inicio"])
    d = deslocamento_aparente(df)
    U = 4.0; u, v = U * np.sin(np.radians(c["b"])), U * np.cos(np.radians(c["b"]))
    res = resumo_vs_vento(d, info["fonte"], u, v, az_cam=0)
    R[nome] = dict(metricas=metricas(df, M, GT, info), vento=res, eixo_verdade=info["eixo_verdade_deg"],
                   eixo_estimado_mediano=float(df.orientacao_deg.iloc[info["inicio"] + 30:].median()))
    dados[nome] = (fr, GT, df, M, info)
    print(nome, round(time.time() - t0), "s")

# lacuna
df1 = dados["S1_direita"][2].copy(); df1.loc[40:49, ["detectou", "cx", "cy"]] = [False, np.nan, np.nan]
dl = deslocamento_aparente(df1)
R["lacuna"] = dict(quadros_sem_deteccao=int(dl.lacuna[40:50].sum()), dx_no_quadro_50=None if np.isnan(dl.at[50, "dx"]) else float(dl.at[50, "dx"]),
                   dx_no_quadro_51_valido=bool(not np.isnan(dl.at[51, "dx"])), dx_interpolado_na_lacuna=bool(dl.dx[40:50].notna().any()))

# varredura contraste x ruído
sw = []
for k in (0.2, 0.4, 0.7, 1.0):
    for rz in (2, 8, 16):
        fr, GT, info = gerar(k=k, ruido=rz, n=70, seed=2)
        df, M = analisar(fr, info["inicio"]); m = metricas(df, M, GT, info, 25)
        sw.append(dict(contraste_k=k, ruido=rz, iou=m["iou_medio"], deteccao=m["taxa_deteccao"]))
sw = pd.DataFrame(sw); R["varredura"] = sw.round(3).to_dict("records"); print("varredura", round(time.time() - t0), "s")

# ERA5 sintético (estrutura do arquivo do CDS: valid_time, latitude desc., longitude)
import xarray as xr
lat = np.array([-23.25, -23.5, -23.75]); lon = np.array([-46.75, -46.5, -46.25])
tt = pd.date_range("2026-11-20 14:00", periods=3, freq="h")
u = np.full((3, 3, 3), 2.0) + np.arange(3)[:, None, None]; vv = np.full((3, 3, 3), -1.0)
xr.Dataset({"u10": (("valid_time", "latitude", "longitude"), u), "v10": (("valid_time", "latitude", "longitude"), vv),
            "t2m": (("valid_time", "latitude", "longitude"), np.full((3, 3, 3), 295.15))},
           coords=dict(valid_time=tt, latitude=lat, longitude=lon)).to_netcdf("exemplos/era5_sintetico.nc")
e = era5_no_ponto("exemplos/era5_sintetico.nc", -23.55, -46.63, "2026-11-20T15:30:00Z")
R["era5_teste"] = dict(**e, esperado_u10=3.5, esperado_v10=-1.0, esperado_t2m_C=22.0,
                       dir_vento_para=dir_vento_para(e["u10"], e["v10"]))
json.dump(R, open("resultados_validacao.json", "w"), indent=1, default=float)

# ---- figuras ----
fig, ax = plt.subplots(1, 3, figsize=(15, 3.6))
for a, nome in zip(ax, cen):
    fr, GT, df, M, info = dados[nome]; i = 85
    a.imshow(fr[i], cmap="gray", vmin=0, vmax=255)
    a.contour(GT[i], [0.5], colors="lime", linewidths=1.5); a.contour(M[i], [0.5], colors="red", linewidths=1.2, linestyles="--")
    a.plot(*info["fonte"], "c+", ms=12); a.set_title(f"{nome} (quadro {i})", fontsize=10); a.axis("off")
ax[0].plot([], [], "lime", label="verdade"); ax[0].plot([], [], "r--", label="segmentação"); ax[0].legend(loc="lower right", fontsize=8)
plt.tight_layout(); plt.savefig("figuras/fig1_segmentacao.png", dpi=130); plt.close()

fr, GT, df, M, info = dados["S1_direita"]
ga = pd.DataFrame([atributos(g) or {} for g in GT])
fig, ax = plt.subplots(1, 3, figsize=(15, 3.6))
for a, col, tit in zip(ax, ["area_px", "cx", "cy"], ["Área aparente (px)", "Centroide x (px)", "Centroide y (px)"]):
    a.plot(df.t_s, df[col], "r", label="estimado"); a.plot(ga.index / FPS, ga[col], "g--", label="verdade")
    a.set_title(tit); a.set_xlabel("t (s)"); a.grid(alpha=.3)
ax[0].legend(); plt.tight_layout(); plt.savefig("figuras/fig2_series_temporais.png", dpi=130); plt.close()

plt.figure(figsize=(6, 3.8))
for rz, g in sw.groupby("ruido"): plt.plot(g.contraste_k, g.iou, "o-", label=f"ruído σ={rz}")
plt.xlabel("contraste da pluma (k)"); plt.ylabel("IoU médio"); plt.ylim(0, 1); plt.grid(alpha=.3); plt.legend(); plt.title("Limite do método: contraste x ruído")
plt.tight_layout(); plt.savefig("figuras/fig3_contraste_ruido.png", dpi=130); plt.close()
print(json.dumps({k: v for k, v in R.items() if k != "varredura"}, indent=1, default=float)); print(sw.round(3).to_string())
