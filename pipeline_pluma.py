"""Pipeline de detecção e análise de pluma.  Veja o README.md.
  python pipeline_pluma.py treinar --data dataset/data.yaml
  python pipeline_pluma.py analisar video.mp4 --pesos runs/pluma/weights/best.pt --sam sam_vit_b_01ec64.pth
  python pipeline_pluma.py era5 --lat -23.55 --lon -46.63 --dia 2026-11-20
  python pipeline_pluma.py comparar atributos.csv era5.nc --fonte 80,300 --az-cam 0 --lat .. --lon .. --t0 2026-11-20T15:00:00Z
"""
import argparse, json, platform, random
import numpy as np, pandas as pd, cv2
from plumalib import atributos, deslocamento_aparente, resumo_vs_vento, era5_no_ponto

SEED = 42


def fixar_sementes():
    random.seed(SEED); np.random.seed(SEED)


def treinar(a):
    from ultralytics import YOLO
    import ultralytics
    fixar_sementes()
    YOLO(a.modelo).train(data=a.data, imgsz=a.imgsz, epochs=a.epocas, seed=SEED, project="runs", name="pluma",
                         hsv_v=0.3, degrees=0, fliplr=0.5)   # aumentos plausíveis: brilho e espelhamento
    json.dump(dict(vars(a), seed=SEED, ultralytics=ultralytics.__version__, python=platform.python_version()),
              open("runs/pluma/config_experimento.json", "w"), indent=2)


def analisar(a):
    from ultralytics import YOLO
    from segment_anything import sam_model_registry, SamPredictor
    yolo = YOLO(a.pesos)
    sam = SamPredictor(sam_model_registry[a.sam_tipo](checkpoint=a.sam))
    cap = cv2.VideoCapture(a.video); fps = cap.get(cv2.CAP_PROP_FPS)
    L, i = [], 0
    while True:
        ok, q = cap.read()
        if not ok:
            break
        r = yolo(q, verbose=False, conf=a.conf)[0]
        l = dict(quadro=i, t_s=i / fps, detectou=False, conf=np.nan)
        if len(r.boxes):
            j = int(r.boxes.conf.argmax()); caixa = r.boxes.xyxy[j].cpu().numpy()
            sam.set_image(cv2.cvtColor(q, cv2.COLOR_BGR2RGB))
            m, _, _ = sam.predict(box=caixa, multimask_output=False)   # PROPOSTA: revisar manualmente
            at = atributos(m[0])
            if at:
                l.update(detectou=True, conf=float(r.boxes.conf[j]), **at)
                if i % a.salvar_cada == 0:
                    cv2.imwrite(f"mascaras/q{i:05d}.png", (m[0] * 255).astype(np.uint8))
        L.append(l); i += 1
    deslocamento_aparente(pd.DataFrame(L)).to_csv("atributos.csv", index=False)


def era5(a):
    import cdsapi   # requer ~/.cdsapirc (conta no CDS)
    d = 0.5
    cdsapi.Client().retrieve("reanalysis-era5-single-levels", {
        "product_type": ["reanalysis"], "variable": ["10m_u_component_of_wind", "10m_v_component_of_wind", "2m_temperature"],
        "year": a.dia[:4], "month": a.dia[5:7], "day": a.dia[8:10], "time": [f"{h:02d}:00" for h in range(24)],
        "data_format": "netcdf", "download_format": "unarchived",
        "area": [a.lat + d, a.lon - d, a.lat - d, a.lon + d]}, "era5.nc")


def comparar(a):
    d = pd.read_csv(a.csv)
    fonte = tuple(float(x) for x in a.fonte.split(","))
    t0 = pd.Timestamp(a.t0)
    t_med = t0 + pd.to_timedelta(d.t_s[d.detectou].median(), unit="s")
    e = era5_no_ponto(a.nc, a.lat, a.lon, t_med)
    print("ERA5:", e); print("Comparação:", json.dumps(resumo_vs_vento(d, fonte, e["u10"], e["v10"], a.az_cam), indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser(); s = p.add_subparsers(dest="cmd", required=True)
    t = s.add_parser("treinar"); t.add_argument("--data", default="dataset/data.yaml"); t.add_argument("--modelo", default="yolo11n.pt")
    t.add_argument("--imgsz", type=int, default=640); t.add_argument("--epocas", type=int, default=100); t.set_defaults(f=treinar)
    n = s.add_parser("analisar"); n.add_argument("video"); n.add_argument("--pesos", default="runs/pluma/weights/best.pt")
    n.add_argument("--sam", default="sam_vit_b_01ec64.pth"); n.add_argument("--sam-tipo", default="vit_b")
    n.add_argument("--conf", type=float, default=0.25); n.add_argument("--salvar-cada", type=int, default=10); n.set_defaults(f=analisar)
    e = s.add_parser("era5"); e.add_argument("--lat", type=float, required=True); e.add_argument("--lon", type=float, required=True)
    e.add_argument("--dia", required=True); e.set_defaults(f=era5)
    c = s.add_parser("comparar"); c.add_argument("csv"); c.add_argument("nc"); c.add_argument("--fonte", required=True)
    c.add_argument("--az-cam", type=float, required=True); c.add_argument("--lat", type=float, required=True)
    c.add_argument("--lon", type=float, required=True); c.add_argument("--t0", required=True); c.set_defaults(f=comparar)
    a = p.parse_args(); import os; os.makedirs("mascaras", exist_ok=True); a.f(a)
