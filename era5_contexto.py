"""Contexto meteorológico de ERA5, não validação da exalação.
Requer arquivo NetCDF real do CDS, coordenadas e instante UTC verificáveis.
"""
import argparse,json,math
from pathlib import Path
import numpy as np,pandas as pd,xarray as xr

def main():
    p=argparse.ArgumentParser();p.add_argument('nc',type=Path);p.add_argument('--lat',type=float,required=True);p.add_argument('--lon',type=float,required=True);p.add_argument('--t0',required=True);p.add_argument('--az-cam',type=float);p.add_argument('--saida',type=Path,default=Path('resultados_video/era5_contexto.json'));a=p.parse_args()
    if not (-90<=a.lat<=90 and -180<=a.lon<=180):p.error('Coordenadas inválidas')
    t=pd.Timestamp(a.t0)
    if t.tzinfo is None:p.error('Informe data/hora com fuso explícito (UTC ou offset)')
    t=t.tz_convert('UTC');mid=t+pd.Timedelta(seconds=10.69)
    with xr.open_dataset(a.nc) as ds:
        td='valid_time' if 'valid_time' in ds.dims else 'time';lon=a.lon%360 if float(ds.longitude.min())>=0 else a.lon
        pt=ds.sortby('latitude').sortby('longitude').sortby(td).interp(latitude=a.lat,longitude=lon).interp({td:np.datetime64(mid.tz_localize(None),'ns')})
        u,v,temp=(float(pt[k].squeeze()) for k in ['u10','v10','t2m'])
        if not np.isfinite([u,v,temp]).all():raise ValueError('Ponto ou hora fora do domínio, ou dado ausente; inclua as horas/células vizinhas')
    speed=math.hypot(u,v);o=dict(arquivo_nc=a.nc.name,lat=a.lat,lon=a.lon,inicio_utc=str(t),instante_central_utc=str(mid),u10_ms=u,v10_ms=v,temperatura_2m_C=temp-273.15,velocidade_ms=speed,direcao_para_graus=math.degrees(math.atan2(u,v))%360 if speed>0 else None,escopo='contextualização regional; não é validação da exalação individual')
    if a.az_cam is not None:
        z=math.radians(a.az_cam);lat=u*math.cos(z)-v*math.sin(z);prof=u*math.sin(z)+v*math.cos(z);o.update(azimute_camera_deg=a.az_cam,vento_lateral_ms=lat,vento_profundidade_ms=prof,fracao_lateral=abs(lat)/speed if speed>0 else None)
    a.saida.parent.mkdir(parents=True,exist_ok=True);a.saida.write_text(json.dumps(o,indent=2,ensure_ascii=False)+'\n');print(json.dumps(o,indent=2,ensure_ascii=False))
if __name__=='__main__':main()
