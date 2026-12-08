"""Download das duas horas que delimitam a gravação. Requer conta CDS e dados disponíveis."""
import argparse
from pathlib import Path
import tempfile

def main():
    p=argparse.ArgumentParser(); p.add_argument('--lat',type=float,default=-23.16375); p.add_argument('--lon',type=float,default=-45.79353); p.add_argument('--saida',type=Path,default=Path('era5_gravacao.nc')); a=p.parse_args()
    if not (-89.5 <= a.lat <= 89.5 and -179.5 <= a.lon <= 179.5): p.error('Coordenadas inválidas para o recorte de ±0,5°')
    import cdsapi
    import xarray as xr
    c=cdsapi.Client(); base={'product_type':['reanalysis'],'variable':['10m_u_component_of_wind','10m_v_component_of_wind','2m_temperature'],'year':['2026'],'month':['12'],'data_format':'netcdf','download_format':'unarchived','area':[a.lat+.5,a.lon-.5,a.lat-.5,a.lon+.5]}
    with tempfile.TemporaryDirectory() as tmp:
        datasets=[]
        for day,hour in [('07','23:00'),('08','00:00')]:
            f=Path(tmp)/f'era5_{day}.nc'; c.retrieve('reanalysis-era5-single-levels',{**base,'day':[day],'time':[hour]},str(f))
            with xr.open_dataset(f) as ds: datasets.append(ds.load())
        td='valid_time' if 'valid_time' in datasets[0].dims else 'time'; combined=xr.concat(datasets,dim=td).sortby(td); a.saida.parent.mkdir(parents=True,exist_ok=True); combined.to_netcdf(a.saida)
    print(f'Arquivo gravado: {a.saida}')
if __name__=='__main__': main()
