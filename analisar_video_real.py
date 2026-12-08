"""Reproduz análise de quadros anotados manualmente; não é detector YOLO/SAM."""
import argparse, json, hashlib
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def atributos(m):
    y,x=np.nonzero(m)
    if len(x)<20: return {}
    _,v=np.linalg.eigh(np.cov(np.stack([x,y])))
    w,h=int(np.ptp(x)+1),int(np.ptp(y)+1)
    return dict(area_px=int(len(x)),largura=w,altura=h,razao_la=w/h,cx=float(x.mean()),cy=float(y.mean()),orientacao_deg=float(np.degrees(np.arctan2(-v[1,1],v[0,1]))%180),frac_imagem=float(m.mean()))


def main():
    p=argparse.ArgumentParser();p.add_argument('video',type=Path);p.add_argument('--anotacoes',type=Path,default=Path(__file__).with_name('anotacoes_video.json'));p.add_argument('--saida',type=Path,default=Path('resultados_video'));a=p.parse_args()
    data=json.loads(a.anotacoes.read_text()); out=a.saida;out.mkdir(parents=True,exist_ok=True)
    for sub in ['mascaras','rotulos_yolo']: (out/sub).mkdir(exist_ok=True)
    c=cv2.VideoCapture(str(a.video)); fps=c.get(cv2.CAP_PROP_FPS); n=int(c.get(cv2.CAP_PROP_FRAME_COUNT))
    if not c.isOpened() or fps<=0: raise ValueError('Vídeo ilegível ou FPS inválido')
    rw,rh=data['coordenadas_referencia']; rows=[]; previews=[]
    for item in data['quadros']:
        i=item['quadro']; c.set(cv2.CAP_PROP_POS_FRAMES,i);ok,f=c.read()
        if not ok: raise ValueError(f'Falha ao ler quadro {i}')
        h,w=f.shape[:2]; assert h>w, 'Orientação esperada: retrato (rotação do MP4 aplicada)'
        m=np.zeros((h,w),np.uint8)
        for poly in item['poligonos']:
            pts=np.rint(np.asarray(poly)*[w/rw,h/rh]).astype(np.int32);pts[:,0]=pts[:,0].clip(0,w-1);pts[:,1]=pts[:,1].clip(0,h-1);cv2.fillPoly(m,[pts],1)
        estado=item['estado']; r=dict(quadro=i,t_s=i/fps,estado=estado,detectou=True if estado=='visivel' else False if estado=='ausente' else None)
        if estado=='visivel':
            r.update(atributos(m)); ys,xs=np.nonzero(m); x0,x1=xs.min(),xs.max()+1;y0,y1=ys.min(),ys.max()+1
            (out/'rotulos_yolo'/f'q{i:05d}.txt').write_text(f'0 {(x0+x1)/2/w:.8f} {(y0+y1)/2/h:.8f} {(x1-x0)/w:.8f} {(y1-y0)/h:.8f}\n')
            cv2.imwrite(str(out/'mascaras'/f'q{i:05d}.png'),m*255)
        elif estado=='ausente':
            r.update(area_px=0,frac_imagem=0); (out/'rotulos_yolo'/f'q{i:05d}.txt').write_text('');cv2.imwrite(str(out/'mascaras'/f'q{i:05d}.png'),m)
        rows.append(r)
        if i in [150,180,240,330,390,450,510,540,570,630]:
            vis=f.copy(); vis[m>0]=(0.65*f[m>0]+0.35*np.array([45,220,75])).astype(np.uint8)
            contours,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE);cv2.drawContours(vis,contours,-1,(70,240,110),2)
            if estado=='visivel': cv2.circle(vis,(round(r['cx']),round(r['cy'])),7,(0,180,255),-1)
            previews.append((i,estado,cv2.cvtColor(vis,cv2.COLOR_BGR2RGB)))
    c.release(); d=pd.DataFrame(rows)
    # Amostragem ~1 s; não são deslocamentos entre quadros consecutivos do vídeo.
    good=d.estado.eq('visivel') & d.estado.shift().eq('visivel')
    for col,src in [('dx','cx'),('dy','cy'),('dt_s','t_s')]: d[col]=d[src].diff().where(good)
    d['vx_px_s']=d.dx/d.dt_s;d['vy_px_s']=d.dy/d.dt_s
    d.to_csv(out/'atributos.csv',index=False,float_format='%.6f'); z=d[d.estado=='visivel']; peak=z.loc[z.area_px.idxmax()]
    summary=dict(arquivo=a.video.name,sha256=hashlib.sha256(a.video.read_bytes()).hexdigest(),fps=fps,quadros_video=n,duracao_aprox_s=n/fps,resolucao_orientada=[w,h],quadros_anotados=len(d),visiveis=len(z),ausentes=int(d.estado.eq('ausente').sum()),incertos=int(d.estado.eq('incerto').sum()),primeiro_visivel_s=float(z.t_s.min()),ultimo_visivel_s=float(z.t_s.max()),area_min_px=int(z.area_px.min()),area_mediana_px=float(z.area_px.median()),area_max_px=int(peak.area_px),pico_s=float(peak.t_s),pico_quadro=int(peak.quadro),pico_fracao=float(peak.frac_imagem),cx_intervalo=[float(z.cx.min()),float(z.cx.max())],cy_intervalo=[float(z.cy.min()),float(z.cy.max())],orientacao_intervalo=[float(z.orientacao_deg.min()),float(z.orientacao_deg.max())],metodo='poligonos manuais aproximados; sem validacao independente',era5_real='nao calculado: metadados geograficos e UTC ausentes; comparacao fisica pouco representativa')
    (out/'resumo.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    fig,ax=plt.subplots(3,1,figsize=(10,8),sharex=True,layout='constrained');ax[0].plot(d.t_s,d.area_px,'o-');ax[0].set_ylabel('Área (px²)');ax[1].plot(d.t_s,d.cx,'o-',label='x');ax[1].plot(d.t_s,d.cy,'o-',label='y');ax[1].legend();ax[1].set_ylabel('Centroide (px)');ax[2].scatter(d.t_s,d.orientacao_deg);ax[2].set_ylabel('Eixo (°)');ax[2].set_ylim(0,180);ax[2].set_xlabel('Tempo aproximado (s)');
    for x in ax:
        x.grid(alpha=.25)
        for t in d.t_s[d.estado=='incerto']: x.axvline(t,color='gray',linestyle=':',alpha=.6)
    fig.suptitle('Pluma exalada: atributos de máscaras manuais (cinza = incerto)');fig.savefig(out/'series_temporais.png',dpi=150);plt.close(fig)
    fig,axs=plt.subplots(2,5,figsize=(12,8),layout='constrained')
    for ax,(i,s,im) in zip(axs.flat,previews): ax.imshow(im);ax.set_title(f'q{i} | {i/fps:.1f} s\n{s}');ax.axis('off')
    fig.suptitle('Contornos aproximados e centroides; sem predição automática');fig.savefig(out/'segmentacao.png',dpi=140);plt.close(fig)
    print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=='__main__': main()
