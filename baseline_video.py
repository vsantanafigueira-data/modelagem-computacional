"""Baseline exploratório: registro afim ORB/RANSAC e diferença positiva de fundo.
Avaliação descritiva na mesma sequência usada para definir os parâmetros; não é teste independente.
"""
import argparse, json
from pathlib import Path
import cv2, numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from analisar_video_real import atributos


def main():
    p=argparse.ArgumentParser();p.add_argument('video');p.add_argument('--saida',type=Path,default=Path('resultados_video'));p.add_argument('--limiar',type=float,default=12);a=p.parse_args();out=a.saida
    d=pd.read_csv(out/'atributos.csv');dest=out/'mascaras_baseline';dest.mkdir(exist_ok=True)
    c=cv2.VideoCapture(a.video); c.set(cv2.CAP_PROP_POS_FRAMES,120);ok,f=c.read()
    if not ok: raise ValueError('Quadro de referência não disponível')
    ref=cv2.cvtColor(f,cv2.COLOR_BGR2GRAY);h,w=ref.shape;clahe=cv2.createCLAHE(clipLimit=2,tileGridSize=(8,8));orb=cv2.ORB_create(nfeatures=3000,fastThreshold=5);roi=np.zeros_like(ref);roi[:round(h*.61),round(w*.30):]=255
    k1,d1=orb.detectAndCompute(clahe.apply(ref),roi);bf=cv2.BFMatcher(cv2.NORM_HAMMING);rows=[];previews=[]
    for _,row in d.iterrows():
        i=int(row.quadro);c.set(cv2.CAP_PROP_POS_FRAMES,i);ok,f=c.read();r=dict(quadro=i,t_s=row.t_s,estado_referencia=row.estado)
        if not ok: raise ValueError(f'Quadro {i} ilegível')
        g=cv2.cvtColor(f,cv2.COLOR_BGR2GRAY);k2,d2=orb.detectAndCompute(clahe.apply(g),roi)
        matches=[pair[0] for pair in bf.knnMatch(d1,d2,k=2) if len(pair)==2 and pair[0].distance<.78*pair[1].distance] if d2 is not None else []
        M,inl=cv2.estimateAffinePartial2D(np.float32([k1[m.queryIdx].pt for m in matches]),np.float32([k2[m.trainIdx].pt for m in matches]),method=cv2.RANSAC,ransacReprojThreshold=3) if len(matches)>=4 else (None,None)
        r['inliers']=int(inl.sum()) if inl is not None else 0
        if M is None or r['inliers']<20: r['registro_ok']=False;rows.append(r);continue
        r.update(registro_ok=True,tx_px=float(M[0,2]),ty_px=float(M[1,2]))
        bg=cv2.warpAffine(ref,M,(w,h));valid=cv2.warpAffine(np.ones_like(ref),M,(w,h))>0
        delta=cv2.GaussianBlur(g.astype('float32')-bg.astype('float32'),(15,15),0)
        m=np.uint8((delta>a.limiar)&valid);m[round(h*.62):]=0
        # Exclui pixels avermelhados da pele; não é segmentador semântico.
        b,gr,red=cv2.split(f.astype(np.int16));m[(red-b>18)&(red-gr>8)]=0
        m=cv2.morphologyEx(m,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9)))
        m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(21,21)))
        m[~valid]=0
        n,lab,stats,_=cv2.connectedComponentsWithStats(m); keep=np.flatnonzero(stats[:,cv2.CC_STAT_AREA]>=1000);keep=keep[keep!=0];m=np.isin(lab,keep)
        r.update(area_px=int(m.sum()),detectou=bool(m.sum()>=3000));r.update(atributos(m))
        if row.estado!='incerto':
            gt=cv2.imread(str(out/'mascaras'/f'q{i:05d}.png'),0)>0
            # A máscara é comparada no quadro completo; áreas não cobertas pelo registro penalizam o método.
            union=(m|gt).sum();r['iou']=float((m&gt).sum()/union) if union else np.nan
            if row.estado=='visivel':r['erro_area_pct']=float(100*(m.sum()-gt.sum())/gt.sum())
        cv2.imwrite(str(dest/f'q{i:05d}.png'),np.uint8(m)*255);rows.append(r)
        if i in [150,180,240,330,390,450,510,540,570,630]:
            vis=f.copy();vis[m]=(f[m]*.6+np.array([0,140,255])*.4).astype(np.uint8);previews.append((i,cv2.cvtColor(vis,cv2.COLOR_BGR2RGB)))
    c.release();z=pd.DataFrame(rows);z.to_csv(out/'baseline.csv',index=False,float_format='%.6f');v=z[z.estado_referencia=='visivel'];neg=z[z.estado_referencia=='ausente'];summary=dict(limiar=a.limiar,registro_ok=int(z.registro_ok.sum()),total_quadros=len(z),iou_medio_visiveis=float(v.iou.mean()),iou_mediano_visiveis=float(v.iou.median()),erro_area_medio_pct=float(v.erro_area_pct.mean()),positivos_visiveis=int(v.detectou.sum()),total_visiveis=len(v),falsos_positivos_ausentes=int(neg.detectou.sum()),total_ausentes=len(neg),referencia='manual aproximada; parâmetros exploratórios na mesma sequência, sem teste independente; q120 é fundo de referência')
    (out/'baseline_resumo.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n');print(summary)
    fig,ax=plt.subplots(2,5,figsize=(12,8),layout='constrained')
    for x,(i,im) in zip(ax.flat,previews):x.imshow(im);x.set_title(f'q{i}');x.axis('off')
    fig.suptitle('Baseline automático: diferença de fundo com registro afim');fig.savefig(out/'baseline_segmentacao.png',dpi=140);plt.close(fig)

if __name__=='__main__': main()
