import numpy as np
import pandas as pd
import plotly.graph_objects as go
from shapely import intersects_xy
from data import BORNEO,LON_MIN,LON_MAX,LAT_MIN,LAT_MAX,make_features
from geometri import proyeksi,quickhull,geografis
PALETTE={'fire':'#B42335','forest':'#28734C','wine':'#862B51','amber':'#C26A1A'}
COLORS={'Fire':PALETTE['fire'],'Non-fire':PALETTE['forest'],'Benar':PALETTE['forest'],'Salah':PALETTE['fire']}
MODEL_COLORS={'SVM':PALETTE['wine'],'LVQ2.1':PALETTE['amber']}

def style_figure(fig):
    fig.update_layout(paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',
                      margin=dict(l=22,r=22,t=65,b=35),legend_title_text='',
                      font=dict(family='Arial, sans-serif',size=15),title_font_size=19,
                      legend=dict(font=dict(size=14)),hoverlabel=dict(font_size=14))
    fig.update_xaxes(automargin=True,tickfont_size=14,title_font_size=15,gridcolor='rgba(180,35,53,.13)')
    fig.update_yaxes(automargin=True,tickfont_size=14,title_font_size=15,gridcolor='rgba(180,35,53,.13)')
    return fig

def map_figure(frame,group,topo=False,hull=None,title=''):
    fig=go.Figure()
    def trace(lon,lat,name,color,mode='markers',size=5,customdata=None,hovertemplate=None):
        kwargs=dict(name=name,mode=mode,customdata=customdata,hovertemplate=hovertemplate)
        if mode=='markers': kwargs['marker']=dict(size=size,color=color,opacity=.78)
        else: kwargs['line']=dict(color=color,width=2)
        if topo: return go.Scattermap(lon=lon,lat=lat,**kwargs)
        return go.Scattergl(x=lon,y=lat,**kwargs)
    geoms=list(BORNEO.geoms) if BORNEO.geom_type=='MultiPolygon' else [BORNEO]
    for i,g in enumerate(geoms):
        lon,lat=g.exterior.xy
        t=trace(list(lon),list(lat),'Batas Borneo',PALETTE['wine'],'lines',hovertemplate='Batas daratan<extra></extra>')
        t.showlegend=(i==0);fig.add_trace(t)
    for label,sub in frame.groupby(group,sort=True):
        dates=sub.date.astype(str).str[:10] if 'date' in sub else ['']*len(sub)
        fig.add_trace(trace(sub.longitude,sub.latitude,str(label),COLORS.get(str(label),PALETTE['amber']),customdata=dates,hovertemplate=('Lon %{lon:.4f} · Lat %{lat:.4f}' if topo else 'Lon %{x:.4f} · Lat %{y:.4f}')+'<br>%{customdata}<extra>%{fullData.name}</extra>'))
    if hull is not None and len(hull)>=2:
        h=list(hull)+([hull[0]] if len(hull)>=3 else [])
        fig.add_trace(trace([x for x,y in h],[y for x,y in h],'Hull deteksi historis',PALETTE['fire'],'lines'))
    if topo:
        fig.update_layout(map=dict(style='white-bg',center=dict(lat=1.3,lon=114),zoom=4.4,layers=[dict(below='traces',sourcetype='raster',source=['https://a.tile.opentopomap.org/{z}/{x}/{y}.png'],sourceattribution='© OpenStreetMap contributors, SRTM; © OpenTopoMap (CC BY-SA 3.0)')]))
    else:
        fig.update_xaxes(title='Longitude (°)',range=[LON_MIN-.3,LON_MAX+.3]);fig.update_yaxes(title='Latitude (°)',range=[LAT_MIN-.3,LAT_MAX+.3],scaleanchor='x',scaleratio=1)
    fig.update_layout(title=title,height=560,margin=dict(l=15,r=15,t=65,b=20),legend=dict(orientation='h',y=1.04));return style_figure(fig)

def historical_hull(df,date):
    day=df.loc[df.date.eq(pd.Timestamp(date))]
    if day.empty: return [],0.,0.,0
    h=quickhull(proyeksi(day.longitude,day.latitude))
    return geografis(h.vertex),h.luas,h.perimeter,len(day)

def prediction_grid(model,date,land=True,resolution=45):
    lon,lat=np.meshgrid(np.linspace(LON_MIN,LON_MAX,resolution),np.linspace(LAT_MIN,LAT_MAX,resolution));lon,lat=lon.ravel(),lat.ravel()
    if land:
        mask=intersects_xy(BORNEO,lon,lat);lon,lat=lon[mask],lat[mask]
    grid=pd.DataFrame({'longitude':lon,'latitude':lat,'date':pd.Timestamp(date)})
    grid['prediction']=np.where(model.predict(make_features(grid))==1,'Fire','Non-fire');return grid

def confusion_figure(cm,name):
    fig=go.Figure(go.Heatmap(z=cm,x=['Non-fire','Fire'],y=['Non-fire','Fire'],colorscale=[[0,'#FDEBE6'],[.5,'#E59A97'],[1,'#8F1932']],showscale=False,hovertemplate='Aktual %{y}<br>Prediksi %{x}<br>Jumlah %{z}<extra></extra>'))
    for i,row in enumerate(cm):
        for j,value in enumerate(row):
            fig.add_annotation(x=['Non-fire','Fire'][j],y=['Non-fire','Fire'][i],text=str(value),showarrow=False,font=dict(size=19,color='#FFFFFF' if value>cm.max()*.72 else '#411421'))
    fig.update_layout(title=name,xaxis_title='Prediksi',yaxis_title='Aktual',height=320,margin=dict(l=10,r=10,t=45,b=10));fig.update_yaxes(autorange='reversed');return style_figure(fig)

def roc_figure(curves):
    fig=go.Figure()
    for name,(fpr,tpr) in curves.items(): fig.add_scatter(x=fpr,y=tpr,name=name,mode='lines',line=dict(color=MODEL_COLORS.get(name,PALETTE['wine']),width=2))
    fig.add_scatter(x=[0,1],y=[0,1],name='Acak',line=dict(dash='dash',color='#28734C'),mode='lines');fig.update_layout(xaxis_title='False Positive Rate',yaxis_title='True Positive Rate',height=350,margin=dict(l=10,r=10,t=15,b=10));return style_figure(fig)
