from pathlib import Path
from io import BytesIO
import json
import zipfile
import math
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from shapely import intersects_xy
from shapely.geometry import shape

DIR = Path(__file__).resolve().parent / 'data'
ZIP_FILE = DIR / 'DL_FIRE_SV-C2_854510.zip'
BORNEO = shape(json.loads((DIR/'borneo.geojson').read_text(encoding='utf-8'))['geometry'])
LON_MIN, LON_MAX = 108.8, 119.3
LAT_MIN, LAT_MAX = -4.3, 7.1
KM_PER_DEG_LAT = 110.574
KM_PER_DEG_LON = 111.320 * math.cos(math.radians((LAT_MIN + LAT_MAX)/2))
FEATURES = ['latitude', 'longitude', 'season_sin', 'season_cos']


def to_xy(longitude, latitude):
    return np.column_stack(((np.asarray(longitude)-114.5)*KM_PER_DEG_LON,
                            (np.asarray(latitude)-1.5)*KM_PER_DEG_LAT))


def load_data(source=None):
    source = ZIP_FILE if source is None else BytesIO(source)
    with zipfile.ZipFile(source) as z:
        names = [n for n in z.namelist() if n.lower().endswith('.csv')]
        if not names or sum(z.getinfo(n).file_size for n in names) > 300_000_000:
            raise ValueError('ZIP harus berisi CSV dengan ukuran total maksimal 300 MB setelah ekstraksi.')
        groups = [[n for n in names if k in n.lower()] for k in ('archive','nrt')]
        if any(len(g)!=1 for g in groups):
            raise ValueError('ZIP harus memuat tepat satu CSV ARCHIVE dan satu CSV NRT.')
        frames=[]
        for group, label in zip(groups, ['ARCHIVE','NRT']):
            with z.open(group[0]) as f:
                part=pd.read_csv(f, dtype=str, encoding='utf-8-sig')
            part.columns=part.columns.str.strip().str.lower()
            if not {'latitude','longitude','acq_date'}.issubset(part.columns):
                raise ValueError('Kolom latitude, longitude, acq_date wajib ada pada kedua CSV.')
            part['source']=label
            frames.append(part)
    df=pd.concat(frames, ignore_index=True)
    raw=len(df)
    for col in ['latitude','longitude']:
        df[col]=pd.to_numeric(df[col], errors='coerce')
    df['date']=pd.to_datetime(df.acq_date, format='%Y-%m-%d', errors='coerce').dt.normalize()
    valid=df.latitude.between(-90,90)&df.longitude.between(-180,180)&df.date.notna()
    df=df.loc[valid].copy()
    invalid=raw-len(df)
    for col in ['acq_time','satellite']:
        if col in df:
            df[col]=df[col].str.strip().str.upper()
    if 'acq_time' in df:
        df['acq_time']=df.acq_time.str.zfill(4)
    if 'satellite' in df:
        df['satellite']=df.satellite.replace({'N':'SNPP','S-NPP':'SNPP','SUOMI NPP':'SNPP'})
    key=['latitude','longitude','date']+[c for c in ['acq_time','satellite'] if c in df]
    before=len(df)
    df=df.drop_duplicates(key).sort_values('date').reset_index(drop=True)
    return df, {'raw':raw,'invalid':invalid,'duplicates':before-len(df),'clean':len(df)}


def filter_data(df, start, end, land=True):
    mask=(df.latitude.between(LAT_MIN,LAT_MAX)&df.longitude.between(LON_MIN,LON_MAX)&
          df.date.between(pd.Timestamp(start),pd.Timestamp(end)))
    out=df.loc[mask].copy()
    if land:
        out=out.loc[intersects_xy(BORNEO,out.longitude.to_numpy(),out.latitude.to_numpy())]
    return out.reset_index(drop=True)


def make_features(frame):
    doy=pd.to_datetime(frame['date']).dt.dayofyear
    angle=2*np.pi*doy/365.25
    return pd.DataFrame({'latitude':frame.latitude,'longitude':frame.longitude,
                         'season_sin':np.sin(angle),'season_cos':np.cos(angle)},index=frame.index)


def make_samples(df,n_fire=5000,buffer_km=5.0,seed=42,land=True):
    if len(df)<10 or n_fire<10 or buffer_km<0:
        raise ValueError('Minimal 10 deteksi dan target 10 sampel per kelas; buffer tidak boleh negatif.')
    rng=np.random.default_rng(seed)
    count=min(int(n_fire),len(df))
    fire=df[['latitude','longitude','date']].sample(n=count,random_state=seed).reset_index(drop=True)
    fire['label']=1
    tree=cKDTree(to_xy(df.longitude,df.latitude))
    dates=df.date.drop_duplicates().to_numpy()
    parts=[]; accepted=0; attempts=0; limit=max(count*100,10000)
    while accepted<count and attempts<limit:
        batch=min(max((count-accepted)*4,1000),limit-attempts,50000)
        lon=rng.uniform(LON_MIN,LON_MAX,batch); lat=rng.uniform(LAT_MIN,LAT_MAX,batch)
        attempts+=batch
        if land:
            mask=intersects_xy(BORNEO,lon,lat); lon,lat=lon[mask],lat[mask]
        if not len(lon): continue
        dist,_=tree.query(to_xy(lon,lat),k=1)
        idx=np.flatnonzero(dist>=buffer_km)[:count-accepted]
        if len(idx):
            parts.append(pd.DataFrame({'latitude':lat[idx],'longitude':lon[idx],
                'date':rng.choice(dates,size=len(idx)), 'label':0,'nearest_fire_km':dist[idx]}))
            accepted+=len(idx)
    if accepted<count:
        raise ValueError(f'Non-fire hanya {accepted}/{count}. Kurangi buffer atau target sampel.')
    nonfire=pd.concat(parts,ignore_index=True)
    samples=pd.concat([fire,nonfire],ignore_index=True).sample(frac=1,random_state=seed).reset_index(drop=True)
    return samples,make_features(samples),samples.label.astype(int),attempts
