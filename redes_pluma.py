"""YOLO11n + SAM ViT-B: demonstração intra-sequência, SEM teste independente.
Executar em ambiente com ultralytics, segment-anything, torch, GPU recomendada.
"""
import argparse,json,shutil
from pathlib import Path
import cv2,numpy as np,pandas as pd

def preparar(video,root,out):
    df=pd.read_csv(root/'resultados_video/atributos.csv'); cap=cv2.VideoCapture(str(video));out.mkdir(parents=True,exist_ok=True)
    # Não misturar treino/val aleatoriamente por quadro. Blocos separados com intervalo.
    # Ainda pertencem à mesma gravação; o bloco de validação é diagnóstico interno.
    rows=[]
    for r in df.itertuples():
        if r.estado=='incerto':continue
        i=int(r.quadro);split='train' if i<=330 else 'val' if i>=450 else 'excluido_intervalo'
        if split.startswith('excluido'):continue
        cap.set(cv2.CAP_PROP_POS_FRAMES,i);ok,img=cap.read()
        if not ok:raise RuntimeError(f'Quadro {i} ilegível')
        for typ in ['images','labels']:(out/typ/split).mkdir(parents=True,exist_ok=True)
        stem=f'q{i:05d}';cv2.imwrite(str(out/'images'/split/(stem+'.png')),img)
        shutil.copyfile(root/'resultados_video/rotulos_yolo'/(stem+'.txt'),out/'labels'/split/(stem+'.txt'))
        rows.append(dict(quadro=i,estado=r.estado,split=split))
    cap.release();df=pd.DataFrame(rows);df.to_csv(out/'divisao.csv',index=False)
    for split in ['train','val']:
        assert (df[df.split==split].estado=='visivel').any(),f'Sem positivos em {split}'
    yaml=out/'data.yaml';yaml.write_text(f'path: {out.resolve()}\ntrain: images/train\nval: images/val\nnames:\n  0: pluma\n')
    return yaml,df

def iou(a,b):
    union=(a|b).sum();return float((a&b).sum()/union) if union else None

def main():
    p=argparse.ArgumentParser();p.add_argument('video',type=Path);p.add_argument('--sam',type=Path,required=True);p.add_argument('--root',type=Path,default=Path(__file__).resolve().parent);p.add_argument('--saida',type=Path,default=Path('redes_resultados'));p.add_argument('--epocas',type=int,default=50);p.add_argument('--preparar-apenas',action='store_true');a=p.parse_args();root=a.root.resolve();out=a.saida.resolve();out.mkdir(parents=True,exist_ok=True)
    yaml,split=preparar(a.video,root,out/'dataset_interno');print(split.groupby(['split','estado']).size())
    if a.preparar_apenas:return
    import torch,ultralytics
    from ultralytics import YOLO
    from segment_anything import sam_model_registry,SamPredictor
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    device='cuda' if torch.cuda.is_available() else 'cpu';dev=0 if device=='cuda' else 'cpu'
    y=YOLO('yolo11n.pt');y.train(data=str(yaml),epochs=a.epocas,imgsz=640,batch=4,workers=0,seed=42,device=dev,project=str(out),name='treino',exist_ok=False,plots=True,hsv_v=.3,degrees=0,fliplr=.5,mosaic=0,mixup=0,translate=0,scale=0,shear=0,perspective=0,erasing=0)
    run=Path(y.trainer.save_dir);best=run/'weights/best.pt';y=YOLO(str(best));metrics=y.val(data=str(yaml),split='val',imgsz=640,device=dev,project=str(out),name='validacao_interna',plots=True,workers=0)
    sam=SamPredictor(sam_model_registry['vit_b'](checkpoint=str(a.sam)).to(device).eval())
    cap=cv2.VideoCapture(str(a.video));df=pd.read_csv(root/'resultados_video/atributos.csv');rows=[];masks=out/'mascaras';masks.mkdir(exist_ok=True);vis=out/'visualizacoes';vis.mkdir(exist_ok=True)
    for r in df.itertuples():
        if r.estado=='incerto':continue
        i=int(r.quadro);cap.set(cv2.CAP_PROP_POS_FRAMES,i);ok,img=cap.read();assert ok
        gt=cv2.imread(str(root/'resultados_video/mascaras'/f'q{i:05d}.png'),0)>0
        sam.set_image(cv2.cvtColor(img,cv2.COLOR_BGR2RGB));pred=y.predict(img,imgsz=640,conf=.25,device=dev,verbose=False)[0];m=np.zeros_like(gt);manual=np.zeros_like(gt);box=None;conf=None
        if len(pred.boxes):
            j=int(pred.boxes.conf.argmax().item());box=pred.boxes.xyxy[j].cpu().numpy();conf=float(pred.boxes.conf[j].item());m=sam.predict(box=box,multimask_output=False)[0][0].astype(bool)
        # SAM assistido por caixa de referência avalia apenas contorno, não detector.
        if gt.any():
            yy,xx=np.nonzero(gt);b=np.array([xx.min(),yy.min(),xx.max()+1,yy.max()+1],dtype=float);manual=sam.predict(box=b,multimask_output=False)[0][0].astype(bool)
        base=cv2.imread(str(root/'resultados_video/mascaras_baseline'/f'q{i:05d}.png'),0)>0
        s=split.loc[split.quadro==i,'split'];phase=s.iloc[0] if len(s) else 'intervalo'
        rows.append(dict(quadro=i,t_s=r.t_s,estado=r.estado,split=phase,detectou=box is not None,conf=conf,iou_yolo_sam=iou(m,gt),iou_sam_caixa_manual=iou(manual,gt) if gt.any() else None,iou_baseline=iou(base,gt),area_sam_px=int(m.sum())))
        cv2.imwrite(str(masks/f'q{i:05d}_yolo_sam.png'),m.astype('uint8')*255);cv2.imwrite(str(masks/f'q{i:05d}_sam_caixa_manual.png'),manual.astype('uint8')*255)
        annotated=img.copy();annotated[m]=(.6*img[m]+.4*np.array([50,210,50])).astype('uint8')
        if box is not None:
            x1,y1,x2,y2=box.astype(int);cv2.rectangle(annotated,(x1,y1),(x2,y2),(0,200,255),2);cv2.putText(annotated,f'pluma {conf:.2f}',(x1,max(18,y1)),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,200,255),2)
        cv2.imwrite(str(vis/f'q{i:05d}.jpg'),annotated)
    cap.release();z=pd.DataFrame(rows);z.to_csv(out/'comparacao_redes.csv',index=False)
    pos=z[(z.split=='val')&(z.estado=='visivel')];neg=z[(z.split=='val')&(z.estado=='ausente')]
    summary={'escopo':'diagnostico intra-sequencia, sem generalizacao independente; referencia manual aproximada','versao_ultralytics':ultralytics.__version__,'torch':torch.__version__,'device':device,'epocas_solicitadas':a.epocas,'seed':42,'pesos':str(best),'precisao_val_interna':float(metrics.box.mp),'revocacao_val_interna':float(metrics.box.mr),'map50_val_interna':float(metrics.box.map50),'map50_95_val_interna':float(metrics.box.map),'n_positivos_val':len(pos),'n_negativos_val':len(neg),'falsos_positivos_val':int(neg.detectou.sum())}
    for k in ['iou_yolo_sam','iou_sam_caixa_manual','iou_baseline']:summary[k+'_val']=float(pos[k].mean()) if len(pos) else None
    (out/'resumo_redes.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n');print(summary)
    fig,ax=plt.subplots(figsize=(8,4),layout='constrained');pos.set_index('quadro')[['iou_yolo_sam','iou_sam_caixa_manual','iou_baseline']].plot(marker='o',ax=ax);ax.set(ylabel='IoU',ylim=(0,1),title='Comparação: bloco interno de validação');fig.savefig(out/'comparacao_redes.png',dpi=150);plt.close(fig)
if __name__=='__main__':main()
