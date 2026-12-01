"""Extrai quadros e divide em treino/val/teste POR SEQUÊNCIA (nunca por quadro).
  python dividir_dataset.py extrair video.mp4 seq01 --cada 5      -> dados/seq01/*.jpg
  python dividir_dataset.py dividir dados --prop 0.7 0.15 0.15    -> dataset/{images,labels}/{train,val,test} + data.yaml
Anote os quadros (CVAT/Roboflow/Label Studio) exportando em formato YOLO (.txt) na mesma pasta da sequência.
"""
import sys, random, shutil, pathlib, argparse, cv2


def extrair(video, seq, cada):
    out = pathlib.Path("dados") / seq; out.mkdir(parents=True, exist_ok=True)
    cap, i = cv2.VideoCapture(video), 0
    while True:
        ok, q = cap.read()
        if not ok: break
        if i % cada == 0: cv2.imwrite(str(out / f"{seq}_{i:05d}.jpg"), q)
        i += 1
    print(len(list(out.glob("*.jpg"))), "quadros em", out)


def dividir(raiz, prop, seed=42):
    seqs = sorted(p for p in pathlib.Path(raiz).iterdir() if p.is_dir())
    random.Random(seed).shuffle(seqs)
    n = len(seqs); ntr, nva = max(1, round(prop[0] * n)), max(1, round(prop[1] * n))
    if n >= 3: ntr = min(ntr, n - 2)
    parts = {"train": seqs[:ntr], "val": seqs[ntr:ntr + nva], "test": seqs[ntr + nva:]}
    for k, ss in parts.items():
        for s in ss:
            for im in s.glob("*.jpg"):
                for sub, src in (("images", im), ("labels", im.with_suffix(".txt"))):
                    d = pathlib.Path("dataset") / sub / k; d.mkdir(parents=True, exist_ok=True)
                    if src.exists(): shutil.copy(src, d / src.name)
        print(k, [s.name for s in ss])
    open("dataset/data.yaml", "w").write("path: dataset\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: pluma\n")
    # trava de segurança: nenhuma sequência em dois conjuntos
    todos = [s.name for ss in parts.values() for s in ss]; assert len(todos) == len(set(todos))


if __name__ == "__main__":
    p = argparse.ArgumentParser(); s = p.add_subparsers(dest="c", required=True)
    e = s.add_parser("extrair"); e.add_argument("video"); e.add_argument("seq"); e.add_argument("--cada", type=int, default=5)
    d = s.add_parser("dividir"); d.add_argument("raiz"); d.add_argument("--prop", type=float, nargs=3, default=[.7, .15, .15])
    a = p.parse_args(); extrair(a.video, a.seq, a.cada) if a.c == "extrair" else dividir(a.raiz, a.prop)
