"""Teste pareado de interpolação 2x (não é super-resolução aprendida).
Mesmo registro afim na resolução nativa; mesmos limiares em unidades da imagem
original; máscaras reduzidas à grade original antes da avaliação.
"""
import argparse,json
from pathlib import Path
import cv2,numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def seg(f,bg,valid,esc,inter):
    h,w=bg.shape
    if esc!=1:
        f=cv2.resize(f,(w*esc,h*esc),interpolation=inter)
        bg=cv2.resize(bg,(w*esc,h*esc),interpolation=inter)
        valid=cv2.resize(valid.astype('uint8'),(w*esc,h*esc),interpolation=cv2.INTER_NEAREST)>0
    g=cv2.cvtColor(f,cv2.COLOR_BGR2GRAY)
    k=lambda n:(n-1)*esc+1
    d=cv2.GaussianBlur(g.astype('float32')-bg.astype('float32'),(k(15),k(15)),0)
    m=np.uint8((d>12)&valid);m[round(h*esc*.62):]=0
    b,gr,r=cv2.split(f.astype('int16'));m[(r-b>18)&(r-gr>8)]=0
    for op,n in [(cv2.MORPH_OPEN,9),(cv2.MORPH_CLOSE,21)]:
        m=cv2.morphologyEx(m,op,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k(n),k(n))))
    m[~valid]=0
    _,lab,stats,_=cv2.connectedComponentsWithStats(m);keep=np.flatnonzero(stats[:,cv2.CC_STAT_AREA]>=1000*esc**2);m=np.isin(lab,keep[keep!=0])
    if esc!=1: m=cv2.resize(m.astype('float32'),(w,h),interpolation=cv2.INTER_AREA)>=.5
    return m

def main():
    p=argparse.ArgumentParser();p.add_argument('video');p.add_argument('--saida',type=Path,default=Path('resultados_video'));a=p.parse_args();out=a.saida
    cv2.setNumThreads(2);cv2.setRNGSeed(42)
    d=pd.read_csv(out/'atributos.csv');c=cv2.VideoCapture(a.video);c.set(cv2.CAP_PROP_POS_FRAMES,120);ok,f=c.read();assert ok
    ref=cv2.cvtColor(f,cv2.COLOR_BGR2GRAY);h,w=ref.shape
    clahe=cv2.createCLAHE(clipLimit=2,tileGridSize=(8,8));orb=cv2.ORB_create(nfeatures=3000,fastThreshold=5);roi=np.zeros_like(ref);roi[:round(h*.61),round(w*.30):]=255
    k1,d1=orb.detectAndCompute(clahe.apply(ref),roi);bf=cv2.BFMatcher(cv2.NORM_HAMMING);rows=[]
    for row in d.itertuples():
        if row.estado=='incerto':continue
        i=int(row.quadro);c.set(cv2.CAP_PROP_POS_FRAMES,i);ok,f=c.read();assert ok
        g=cv2.cvtColor(f,cv2.COLOR_BGR2GRAY);k2,d2=orb.detectAndCompute(clahe.apply(g),roi)
        matches=[pair[0] for pair in bf.knnMatch(d1,d2,k=2) if len(pair)==2 and pair[0].distance<.78*pair[1].distance] if d2 is not None else []
        M,inl=cv2.estimateAffinePartial2D(np.float32([k1[m.queryIdx].pt for m in matches]),np.float32([k2[m.trainIdx].pt for m in matches]),method=cv2.RANSAC,ransacReprojThreshold=3) if len(matches)>=4 else (None,None)
        if M is None or inl.sum()<20:raise RuntimeError(f'Falha de registro q{i}; teste pareado interrompido')
        bg=cv2.warpAffine(ref,M,(w,h));valid=cv2.warpAffine(np.ones_like(ref),M,(w,h))>0
        gt=cv2.imread(str(out/'mascaras'/f'q{i:05d}.png'),0)>0
        for name,esc,inter in [('nativa',1,0),('bicubica_2x',2,cv2.INTER_CUBIC),('lanczos_2x',2,cv2.INTER_LANCZOS4)]:
            m=seg(f,bg,valid,esc,inter);union=(m|gt).sum();rows.append(dict(quadro=i,estado=row.estado,metodo=name,iou=float((m&gt).sum()/union) if union else np.nan,area_px=int(m.sum()),erro_area_pct=float(100*(m.sum()-gt.sum())/gt.sum()) if gt.any() else np.nan,detectou=bool(m.sum()>=3000)))
    c.release();z=pd.DataFrame(rows);z.to_csv(out/'ampliacao.csv',index=False);summary={}
    for name,g in z.groupby('metodo',sort=False):
        v=g[g.estado=='visivel'];n=g[g.estado=='ausente'];summary[name]=dict(iou_medio=float(v.iou.mean()),iou_mediano=float(v.iou.median()),erro_area_medio_pct=float(v.erro_area_pct.mean()),positivos=int(v.detectou.sum()),n_positivos=len(v),falsos_positivos=int(n.detectou.sum()),n_negativos=len(n))
    for s in summary.values():s['delta_iou_vs_nativa']=s['iou_medio']-summary['nativa']['iou_medio']
    (out/'ampliacao_resumo.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n');print(json.dumps(summary,indent=2))
    fig,ax=plt.subplots(figsize=(8,4.5),layout='constrained');v=z[z.estado=='visivel'].pivot(index='quadro',columns='metodo',values='iou');v.plot(ax=ax,marker='o');ax.set(ylabel='IoU vs. máscara aproximada',xlabel='Quadro',ylim=(0,1),title='Ampliação 2×: comparação pareada na grade original');ax.grid(alpha=.25);fig.savefig(out/'ampliacao.png',dpi=150);plt.close(fig)
if __name__=='__main__':main()
