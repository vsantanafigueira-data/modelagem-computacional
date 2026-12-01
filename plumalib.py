"""Funções centrais do pipeline de pluma (independentes de YOLO/SAM; testáveis)."""
import numpy as np, pandas as pd


def atributos(mask):
    """Atributos APARENTES (pixels) de uma máscara booleana. Eixo em graus (y para cima, 0-180)."""
    m = np.asarray(mask).astype(bool)
    ys, xs = np.nonzero(m)
    if xs.size < 20:
        return None
    cov = np.cov(np.vstack([xs, ys]).astype(float))
    _, v = np.linalg.eigh(cov)
    ex, ey = v[0, 1], v[1, 1]
    larg, alt = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
    return dict(area_px=int(xs.size), largura=int(larg), altura=int(alt), razao_la=float(larg / alt),
                cx=float(xs.mean()), cy=float(ys.mean()),
                orientacao_deg=float(np.degrees(np.arctan2(-ey, ex)) % 180.0),
                frac_imagem=float(m.mean()))


def iou(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else np.nan


def angulo_img(dx, dy):
    """Direção de um vetor de imagem (dx p/ direita, dy p/ baixo) em graus, anti-horário a partir de +x, y p/ cima."""
    return float(np.degrees(np.arctan2(-dy, dx)) % 360)


def dif_angular(a, b):
    return float((a - b + 180) % 360 - 180)


# ---- convenções do vento (ERA5: u = para leste, v = para norte) ----
def dir_vento_para(u, v):
    """Azimute (graus, a partir do Norte, horário) PARA ONDE o vento sopra."""
    return float(np.degrees(np.arctan2(u, v)) % 360)


def vento_lateral(u, v, az_cam):
    """Componente do vento (m/s) para a DIREITA da imagem. az_cam = azimute para onde a câmera aponta."""
    b = np.radians(az_cam + 90)
    return float(u * np.sin(b) + v * np.cos(b))


def vento_profundidade(u, v, az_cam):
    """Componente do vento (m/s) afastando-se da câmera (invisível na imagem, salvo perspectiva)."""
    b = np.radians(az_cam)
    return float(u * np.sin(b) + v * np.cos(b))


# ---- análise temporal ----
def deslocamento_aparente(df, lacuna_max=5, salto_max_px=80):
    """Δc = c(t+1)-c(t) em px, só entre detecções separadas por <= lacuna_max quadros.
    Lacunas longas NÃO são interpoladas: o deslocamento fica NaN."""
    d = df.copy().reset_index(drop=True)
    det = d["detectou"].astype(bool) & d["cx"].notna()
    d["lacuna"] = ~det
    for c in ("dx", "dy", "dt_s"):
        d[c] = np.nan
    prev = None
    for i in d.index[det]:
        if prev is not None:
            nq = d.at[i, "quadro"] - d.at[prev, "quadro"]
            dx, dy = d.at[i, "cx"] - d.at[prev, "cx"], d.at[i, "cy"] - d.at[prev, "cy"]
            if nq <= lacuna_max and np.hypot(dx, dy) <= salto_max_px * nq:
                d.at[i, "dx"], d.at[i, "dy"], d.at[i, "dt_s"] = dx, dy, d.at[i, "t_s"] - d.at[prev, "t_s"]
        prev = i
    d["vx_px_s"], d["vy_px_s"] = d["dx"] / d["dt_s"], d["dy"] / d["dt_s"]
    return d


def resumo_vs_vento(d, fonte_xy, u, v, az_cam):
    """Compara o lado para onde a pluma se estende (fonte -> centroide) com o vento lateral.
    Evidência de associação possível; NÃO prova causalidade."""
    ok = d[d["detectou"].astype(bool) & d["cx"].notna()]
    rx, ry = (ok["cx"] - fonte_xy[0]).median(), (ok["cy"] - fonte_xy[1]).median()
    lat, prof = vento_lateral(u, v, az_cam), vento_profundidade(u, v, az_cam)
    return dict(eixo_img_deg=angulo_img(rx, ry), vento_para_deg=dir_vento_para(u, v),
                vento_lateral_ms=lat, vento_profundidade_ms=prof,
                frac_lateral=abs(lat) / max(np.hypot(u, v), 1e-9),
                lado_observado=int(np.sign(rx)), lado_vento=int(np.sign(lat)),
                concordam=bool(np.sign(rx) == np.sign(lat)))


# ---- ERA5 ----
def era5_no_ponto(nc, lat, lon, t_utc):
    """Interpola u10, v10, t2m (°C) no ponto e no instante (UTC). Também devolve a célula mais próxima."""
    import xarray as xr
    ds = xr.open_dataset(nc)
    tdim = "valid_time" if "valid_time" in ds.dims else "time"
    t = pd.Timestamp(t_utc)
    t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
    t = np.datetime64(t.tz_localize(None), "ns")
    ds = ds.sortby("latitude").sortby("longitude")
    p = ds.interp(latitude=lat, longitude=lon).interp({tdim: t})
    near = ds.sel(latitude=lat, longitude=lon, method="nearest")
    return dict(u10=float(p["u10"]), v10=float(p["v10"]),
                t2m_C=float(p["t2m"]) - 273.15 if "t2m" in p else np.nan,
                lat_celula=float(near.latitude), lon_celula=float(near.longitude))
