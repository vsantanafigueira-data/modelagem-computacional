"""Gerador de vídeo SINTÉTICO de pluma com verdade conhecida (só para validar o código)."""
import numpy as np

H, W = 360, 640


def gerar(vx=3.0, rise=0.8, k=1.0, ruido=2.0, n=100, inicio=10, seed=0, fonte=(80, 300)):
    """Puffs gaussianos lançados a cada quadro, deslocando-se com (vx, rise) px/quadro (+ turbulência)."""
    rng = np.random.default_rng(seed)
    sx, sy = fonte
    yy, xx = np.arange(H)[:, None], np.arange(W)[None, :]
    bg = np.linspace(150, 205, H)[:, None] * np.ones((1, W))
    bg += 25 * np.exp(-((xx - 520) ** 2 + (yy - 70) ** 2) / (2 * 45 ** 2))   # nuvem estática (distrator)
    bg[310:, :] = 95
    bg[290:330, 74:87] = 60                                                   # chaminé
    npf = n - inicio
    walk = np.cumsum(rng.normal(0, 0.6, (npf, n, 2)), axis=1)
    frames = np.zeros((n, H, W), np.uint8)
    masks = np.zeros((n, H, W), bool)
    for t in range(n):
        s = np.zeros((H, W), np.float32)
        for p in range(npf):
            age = t - (inicio + p)
            if age < 0:
                continue
            cx, cy = sx + vx * age + walk[p, age, 0], sy - rise * age + walk[p, age, 1]
            sig, amp = 4 + 0.35 * age, 0.10 * np.exp(-age / 40)
            r = int(3 * sig) + 1
            x0, x1, y0, y1 = int(max(cx - r, 0)), int(min(cx + r + 1, W)), int(max(cy - r, 0)), int(min(cy + r + 1, H))
            if x0 >= x1 or y0 >= y1:
                continue
            gx = np.exp(-((np.arange(x0, x1) - cx) ** 2) / (2 * sig ** 2))
            gy = np.exp(-((np.arange(y0, y1) - cy) ** 2) / (2 * sig ** 2))
            s[y0:y1, x0:x1] += amp * np.outer(gy, gx)
        a = 1 - np.exp(-k * s)
        img = bg * (1 - a) + 245 * a + rng.normal(0, 2) + rng.normal(0, ruido, (H, W))
        frames[t] = np.clip(img, 0, 255).astype(np.uint8)
        masks[t] = a > 0.10                                                   # "visível" = alfa > 0,10
    return frames, masks, dict(eixo_verdade_deg=float(np.degrees(np.arctan2(rise, vx)) % 180),
                               fonte=fonte, inicio=inicio, vx=vx, rise=rise, k=k, ruido=ruido)
