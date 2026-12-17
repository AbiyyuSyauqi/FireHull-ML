import hashlib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from shapely import intersects_xy
from data import (load_data,filter_data,make_samples,make_features,BORNEO,FEATURES,LON_MIN,LON_MAX,LAT_MIN,LAT_MAX)
from models import train_models,DISTANCES
from visual import map_figure,historical_hull,prediction_grid,confusion_figure,roc_figure,MODEL_COLORS,PALETTE,style_figure

st.set_page_config(page_title='FireHull-ML',layout='wide',initial_sidebar_state='expanded')
st.markdown("""<style>
.block-container {max-width:1480px;padding-top:2.8rem;padding-bottom:3rem;}
.firehull-header {display:flex;align-items:center;justify-content:space-between;gap:1.5rem;flex-wrap:wrap;border-bottom:2px solid #B42335;padding:0 0 1.25rem;margin:0 0 .45rem;}
.firehull-header h1.firehull-wordmark {font-family:Georgia,'Times New Roman',serif;font-weight:700;font-size:clamp(2.6rem,5vw,4.1rem);letter-spacing:-.075em;line-height:1.1;margin:0;padding:0;color:inherit;}
.firehull-wordmark em {color:#B42335;font-weight:700;}
.firehull-wordmark .ml {font-family:Arial,sans-serif;font-style:normal;font-size:.35em;letter-spacing:.045em;font-weight:700;margin-left:.65rem;vertical-align:middle;border:1px solid currentColor;border-radius:4px;padding:.22em .38em;}
.firehull-subtitle {font-size:1.13rem;font-weight:500;margin:.5rem 0 0;line-height:1.5;}
.firehull-credit {font-size:.98rem;line-height:1.7;text-align:right;border-left:2px solid #B42335;padding-left:1.1rem;}
.firehull-credit strong {font-size:1.12rem;}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p, [data-testid="stCaptionContainer"] span {color:inherit!important;opacity:1!important;font-size:.94rem;line-height:1.55;}
[data-testid="stMetric"] {border:1px solid rgba(180,35,53,.32);border-top:3px solid #B42335;border-radius:9px;padding:1rem 1.1rem;min-height:110px;}
[data-testid="stMetricLabel"] p {font-size:.98rem;font-weight:550;color:inherit;}
[data-testid="stMetricValue"] {font-size:clamp(1.45rem,2.1vw,2rem);font-weight:650;letter-spacing:-.035em;}
[data-testid="stSidebar"] {border-right:1px solid rgba(180,35,53,.24);}
[data-testid="stSidebar"] h2 {font-size:1.4rem;letter-spacing:-.035em;}
[data-testid="stSidebar"] h3 {font-size:1.12rem;}
[data-testid="stWidgetLabel"] p {font-size:1rem;font-weight:500;}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {gap:.75rem;}
.stTabs [data-baseweb="tab-list"] {gap:.5rem;border-bottom:1px solid rgba(180,35,53,.25);}
.stTabs [data-baseweb="tab"] {font-size:.98rem;font-weight:600;padding:.75rem .8rem;height:auto;color:inherit;}
.stTabs [data-baseweb="tab"][aria-selected="true"] {font-weight:700;background:rgba(180,35,53,.09);border-radius:6px 6px 0 0;}
[data-testid="stButton"] button,[data-testid="stDownloadButton"] button,[data-testid="stFormSubmitButton"] button {font-weight:600;border-radius:7px;min-height:2.65rem;}
[data-testid="stExpander"] summary {font-weight:600;}
[data-testid="stPlotlyChart"] {border:1px solid rgba(180,35,53,.19);border-radius:9px;padding:.35rem;}
@media (prefers-color-scheme:dark) {.firehull-wordmark em {color:#F17B88;}}
@media (max-width:700px) {.block-container {padding-left:1rem;padding-right:1rem;}.firehull-credit {text-align:left;}.firehull-header {gap:.8rem;}.firehull-subtitle {font-size:1rem;}.stTabs [data-baseweb="tab"] {padding:.65rem .55rem;}}
</style>""",unsafe_allow_html=True)
st.markdown("""<div class="firehull-header"><div><h1 class="firehull-wordmark">Fire<em>Hull</em><span class="ml">ML</span></h1><p class="firehull-subtitle">Analisis spasial dan klasifikasi hotspot Borneo</p></div><div class="firehull-credit"><strong>NASA FIRMS VIIRS</strong><br>SVM &amp; LVQ2.1</div></div>""",unsafe_allow_html=True)

@st.cache_data(show_spinner='Membaca dan membersihkan ZIP FIRMS...',max_entries=2)
def get_data(source):
    return load_data(source)

@st.cache_data(show_spinner=False,max_entries=3)
def get_filtered(source,start,end,land):
    df,_=get_data(source)
    return filter_data(df,start,end,land)

@st.cache_resource(show_spinner=False,max_entries=3)
def experiment(source,start,end,land,n,buffer,seed,C,kernel,gamma,proto,epochs,lr,test_size,metric,p,window):
    df=get_filtered(source,start,end,land)
    samples,X,y,attempts=make_samples(df,n,buffer,seed,land)
    result=train_models(X,y,C=C,gamma=gamma,kernel=kernel,prototypes=proto,epochs=epochs,lr=lr,seed=seed,test_size=test_size,metric=metric,p=p,window=window)
    return samples,X,result,attempts

with st.sidebar:
    st.header('Pengaturan analisis')
    st.subheader('Sumber data')
    upload=st.file_uploader('Dataset ZIP opsional (ARCHIVE + NRT)',type=['zip'])
    source=upload.getvalue() if upload else None
    try:
        raw,audit=get_data(source)
        if raw.empty: raise ValueError('Tidak ada data valid.')
    except Exception as e:
        st.error(str(e));st.stop()
    earliest,latest=raw.date.min().date(),raw.date.max().date()
    source_id=hashlib.sha256(source).hexdigest() if source else 'bawaan'
    st.caption(f'Data tersedia: {earliest:%d/%m/%Y} – {latest:%d/%m/%Y}')
    guide=st.checkbox('Gunakan rentang 29/09/2025–29/09/2026',key='guide_'+source_id)
    if guide:
        start=pd.Timestamp('2025-09-29').date();end=pd.Timestamp('2026-09-29').date()
    else:
        period=st.date_input('Periode data ML',(earliest,latest),min_value=earliest,max_value=latest,format='DD/MM/YYYY',key='period_'+source_id)
        if len(period)!=2: st.warning('Pilih tanggal awal dan akhir.');st.stop()
        start,end=period
    land=st.checkbox('Batasi ke daratan utama Borneo',value=True,help='Jika nonaktif, koordinat dibatasi oleh kotak geografis yang mencakup Borneo.')
    topo=st.radio('Peta',['Planar (offline)','OpenTopoMap (online)'])=='OpenTopoMap (online)'
    st.divider()
    st.subheader('Sampling dan split')
    n=st.number_input('Target sampel per kelas',min_value=50,max_value=10000,value=5000,step=250)
    buffer=st.slider('Buffer Non-fire (km)',0.0,20.0,5.0,.5)
    seed=st.number_input('Random seed',0,999999,42)
    test_size=st.selectbox('Porsi testing',[.2,.3,.4],index=1,format_func=lambda x:f'{x:.0%}')
    st.divider()
    st.subheader('SVM')
    C=st.select_slider('C',options=[.01,.1,1.,10.,100.],value=1.)
    kernel=st.selectbox('Kernel',['rbf','linear','poly','sigmoid'])
    gamma=st.selectbox('Gamma',['scale','auto'])
    st.divider()
    st.subheader('LVQ2.1')
    metric=st.selectbox('Metrik jarak',list(DISTANCES),format_func=DISTANCES.get)
    p=st.number_input('Orde Minkowski (p)',min_value=1.0,max_value=5.0,value=3.0,step=.5,help='p=1 identik dengan Manhattan; p=2 identik dengan Euclidean.') if metric=='minkowski' else 3.0
    window=st.slider('Relative window',.05,.5,.2,.05,help='Pasangan prototipe diperbarui jika kelas berbeda dan selisih jarak relatif lebih kecil dari window.')
    proto=st.slider('Prototipe per kelas',1,20,5)
    epochs=st.slider('Epoch',5,100,30,5)
    lr=st.select_slider('Learning rate',options=[.001,.005,.01,.025,.05,.1,.2],value=.05)
    if n>=8000 or epochs>=80 or C>=100:
        st.caption('Konfigurasi besar dapat memperpanjang proses training.')
    run=st.button('Latih dan bandingkan model',type='primary',use_container_width=True)
    st.caption('Tema: Settings → Theme. OpenTopoMap memerlukan koneksi internet.')

filtered=get_filtered(source,start,end,land)
a,b,c,d=st.columns(4)
a.metric('Rekaman mentah',f"{audit['raw']:,}");b.metric('Deteksi tersaring',f'{len(filtered):,}');c.metric('Hari pengamatan',filtered.date.nunique());d.metric('Fitur model',len(FEATURES))
config=(source_id,start,end,land,n,buffer,seed,C,kernel,gamma,proto,epochs,lr,test_size,metric,p,window)
if run:
    st.session_state.pop('run_result',None)
    if len(filtered)<10: st.error('Data terlalu sedikit untuk training.');st.stop()
    try:
        with st.spinner('Membentuk sampel, melatih SVM dan LVQ2.1, serta mengevaluasi testing...'):
            samples,X,result,attempts=experiment(source,start,end,land,n,buffer,seed,C,kernel,gamma,proto,epochs,lr,test_size,metric,p,window)
        st.session_state['run_result']=(config,samples,X,result,attempts)
    except Exception as e: st.error(f'Eksperimen gagal: {e}')
current=st.session_state.get('run_result');ready=current is not None and current[0]==config
if current is not None and not ready: st.warning('Konfigurasi berubah. Klik Latih dan bandingkan model untuk hasil yang sesuai.')
if not ready and current is None: st.warning('Peta historis tersedia. Untuk melihat evaluasi dan klasifikasi, pilih parameter lalu klik **Latih dan bandingkan model**.')
if ready:
    _,samples,X,result,attempts=current
    st.caption(f'Konfigurasi aktif: SVM {kernel.upper()} | LVQ2.1 {DISTANCES[metric]}'+(f' (p={p:g})' if metric=='minkowski' else '')+f' | window={window:.2f} | testing={test_size:.0%}')

tabs=st.tabs(['Peta historis','Sampel & fitur','Evaluasi model','Analisis LVQ2.1','Peta klasifikasi','Metodologi'])
with tabs[0]:
    st.subheader('Deteksi FIRMS historis')
    if filtered.empty: st.warning('Tidak ada deteksi pada rentang ini.')
    else:
        day=st.date_input('Tanggal deteksi',filtered.date.max().date(),min_value=filtered.date.min().date(),max_value=filtered.date.max().date(),format='DD/MM/YYYY',key=f'day_{source_id}_{start}_{end}_{land}')
        daily=filtered.loc[filtered.date.eq(pd.Timestamp(day))].copy();daily['group']='Fire'
        show_hull=st.checkbox('Tampilkan Convex Hull QuickHull historis',True)
        h,area,perim,count=historical_hull(filtered,day) if show_hull else ([],0,0,len(daily))
        cols=st.columns(3);cols[0].metric('Deteksi tanggal ini',count);cols[1].metric('Luas hull (km²)',f'{area:,.2f}' if show_hull else '—');cols[2].metric('Perimeter (km)',f'{perim:,.2f}' if show_hull else '—')
        st.plotly_chart(map_figure(daily,'group',topo,h if show_hull else None,'Sebaran hotspot'),use_container_width=True,key='historical')
        st.caption('Hull adalah batas geometris sebaran deteksi, bukan luas terbakar dan bukan fitur model ML.')
        counts=filtered.groupby('date').size().rename('Deteksi').reset_index()
        st.plotly_chart(style_figure(px.line(counts,x='date',y='Deteksi',title='Jumlah deteksi per hari',color_discrete_sequence=[PALETTE['fire']])),use_container_width=True)
        st.dataframe(filtered.head(100),use_container_width=True)
        st.download_button('Unduh data tersaring (CSV)',filtered.to_csv(index=False).encode('utf-8'),'firms_filtered.csv','text/csv')
    with st.expander('Audit dataset'):
        st.dataframe(pd.DataFrame([audit]),hide_index=True,use_container_width=True)
    if 'satellite' in filtered: st.caption('Kode satelit pada data tersaring: '+', '.join(map(str,filtered.satellite.dropna().unique())))
with tabs[1]:
    st.subheader('Pembentukan dataset klasifikasi')
    if ready:
        cols=st.columns(4);cols[0].metric('Fire',int(samples.label.sum()));cols[1].metric('Non-fire',int((samples.label==0).sum()));cols[2].metric('Train',len(result['train']));cols[3].metric('Test',len(result['test']))
        split=samples[['label']].copy();split['split']='Train';split.loc[result['test'],'split']='Test'
        st.dataframe(pd.crosstab(split['split'],split.label).rename(columns={0:'Non-fire',1:'Fire'}),use_container_width=True)
        show=samples.assign(group=np.where(samples.label==1,'Fire','Non-fire'))
        st.plotly_chart(map_figure(show,'group',topo,title='Distribusi Fire dan pseudo-absence'),use_container_width=True,key='samples_map')
        st.caption(f'Kandidat Non-fire diperiksa: {attempts:,}. Jarak minimum aktual ke deteksi terdekat: {samples.nearest_fire_km.min():.3f} km (pendekatan planar).')
        export=samples.join(X[['season_sin','season_cos']]).assign(split=split['split'])
        st.dataframe(export.head(100),use_container_width=True)
        st.download_button('Unduh sampel & fitur (CSV)',export.to_csv(index=False).encode(),'ml_samples.csv','text/csv')
    else: st.warning('Latih model untuk menampilkan sampel yang dihasilkan.')
    st.markdown('**Fitur:** latitude, longitude, season_sin, season_cos. Label Fire = 1, Non-fire = 0.')
    st.latex(r'\theta=2\pi\frac{day\_of\_year}{365.25},\quad season\_sin=\sin\theta,\quad season\_cos=\cos\theta')
with tabs[2]:
    st.subheader('Perbandingan pada test set yang sama')
    if ready:
        metrics=result['metrics']
        sm,lm,dm=st.columns(3)
        svm_acc,lvq_acc=metrics.Accuracy.tolist()
        sm.metric('Accuracy SVM',f'{svm_acc:.2%}')
        lm.metric('Accuracy LVQ2.1',f'{lvq_acc:.2%}')
        dm.metric('Selisih akurasi',f'{abs(svm_acc-lvq_acc)*100:.2f} pp')
        st.caption('Akurasi tertinggi pada eksperimen ini: '+('SVM' if svm_acc>lvq_acc else 'LVQ2.1' if lvq_acc>svm_acc else 'Setara'))
        formats={c:'{:.2%}' for c in ['Accuracy','Precision','Recall','F1','ROC-AUC']}
        formats.update({'Train (s)':'{:.3f}','Predict (ms)':'{:.3f}'})
        st.dataframe(metrics.style.format(formats),use_container_width=True,hide_index=True)
        melted=metrics.melt(id_vars='Model',value_vars=['Accuracy','Precision','Recall','F1','ROC-AUC'],var_name='Metrik',value_name='Nilai')
        st.plotly_chart(style_figure(px.bar(melted,x='Metrik',y='Nilai',color='Model',color_discrete_map=MODEL_COLORS,barmode='group',range_y=[0,1.05])),use_container_width=True)
        for col,name in zip(st.columns(2),['SVM','LVQ2.1']):
            with col: st.plotly_chart(confusion_figure(result['cm'][name],name),use_container_width=True,key='cm_'+name)
        st.plotly_chart(roc_figure(result['curves']),use_container_width=True)
        st.caption('ROC-AUC SVM memakai probabilitas kelas 1; LVQ2.1 memakai selisih jarak minimum ke prototipe Non-fire dan Fire (bukan probabilitas).')
        st.download_button('Unduh metrik evaluasi (CSV)',metrics.assign(**result['config']).to_csv(index=False).encode(),'ml_metrics.csv','text/csv')
        test=samples.iloc[result['test']].copy()
        for name,(pred,score) in result['predictions'].items(): test[name+'_prediction']=pred;test[name+'_score']=score
        st.download_button('Unduh prediksi testing (CSV)',test.to_csv(index=False).encode(),'ml_test_predictions.csv','text/csv')
    else: st.warning('Belum ada model terlatih.')
with tabs[3]:
    st.subheader('Learning Vector Quantization 2.1')
    st.caption('Pembaruan prototipe berdasarkan dua jarak terdekat dan relative window.')
    st.write('Metrik terpilih: '+DISTANCES[metric]+(f' (p={p:g})' if metric=='minkowski' else ''))
    if metric=='euclidean': st.latex(r'd(x,w)=\sqrt{\sum_j(x_j-w_j)^2}')
    elif metric=='manhattan': st.latex(r'd(x,w)=\sum_j|x_j-w_j|')
    else: st.latex(r'd(x,w)=\left(\sum_j|x_j-w_j|^p\right)^{1/p}')
    st.latex(r'R=\frac{|d_1-d_2|}{d_1+d_2},\qquad R<\omega')
    if ready:
        lvq=result['models']['LVQ2.1'].named_steps['lvq21']
        history=result['history']
        updates=int(history.updated_pairs.sum()); total=len(result['train'])*len(history)
        a,b,c=st.columns(3)
        a.metric('Pasangan diperbarui',f'{updates:,}')
        b.metric('Bobot diperbarui',f'{updates*2:,}')
        c.metric('Proporsi update',f'{updates/total:.2%}')
        if updates==0: st.warning('Tidak ada pasangan yang memenuhi syarat window. Prototipe tetap pada posisi awal.')
        st.plotly_chart(style_figure(px.line(history,x='epoch',y='train_accuracy',title='Akurasi training per epoch',color_discrete_sequence=[PALETTE['forest']])),use_container_width=True)
        st.plotly_chart(style_figure(px.bar(history,x='epoch',y=['updated_pairs','skip_class','skip_window','skip_zero'],title='Keputusan update per epoch',color_discrete_sequence=[PALETTE['forest'],PALETTE['wine'],PALETTE['fire'],PALETTE['amber']])),use_container_width=True)
        st.caption('Akurasi training bukan hasil validasi. Setiap sampel menghasilkan paling banyak satu update pasangan.')
        trace=result['trace']
        st.subheader('Contoh update aktual')
        if trace is not None:
            st.caption(f"Epoch {trace['epoch']} · indeks training {trace['sample']} · label {trace['label']} · alpha={trace['alpha']:.5f}")
            a,b,c=st.columns(3)
            a.metric('D1 / Winner',f"{trace['d1']:.5f}")
            b.metric('D2 / Runner-up',f"{trace['d2']:.5f}")
            c.metric('Jarak relatif',f"{trace['relative']:.5f}")
            st.write(f"R = {trace['relative']:.5f} < window {lvq.window:.2f}; pasangan diperbarui.")
            rows=[]
            for i,role in enumerate(['Winner','Runner-up']):
                index=trace['winner'] if i==0 else trace['runner_up']
                label=int(trace['classes'][i])
                for state in ['before','after']:
                    rows.append({'Prototipe':f'{role} W{index+1}','Label':label,'Tahap':'Sebelum' if state=='before' else 'Sesudah',**dict(zip(FEATURES,trace[state][i]))})
            st.dataframe(pd.DataFrame(rows),hide_index=True,use_container_width=True)
            st.dataframe(pd.DataFrame([dict(zip(FEATURES,trace['x']))],index=['Input X']),use_container_width=True)
            st.caption('Semua nilai berada pada ruang fitur yang telah distandardisasi.')
        else: st.warning('Belum ada update yang memenuhi syarat pada konfigurasi ini.')
        st.subheader('Prototipe awal dan akhir')
        rows=[]
        for phase,weights in [('Awal',lvq.initial_prototypes_),('Akhir',lvq.prototypes_)]:
            for i,(weight,label) in enumerate(zip(weights,lvq.prototype_labels_)):
                rows.append({'Prototipe':f'W{i+1}','Label':int(label),'Tahap':phase,**dict(zip(FEATURES,weight))})
        table=pd.DataFrame(rows)
        st.dataframe(table,hide_index=True,use_container_width=True)
        st.download_button('Unduh prototipe (CSV)',table.to_csv(index=False).encode(),'lvq21_prototypes.csv','text/csv')
        st.download_button('Unduh riwayat training (CSV)',history.to_csv(index=False).encode(),'lvq21_history.csv','text/csv')
    else: st.warning('Latih model untuk melihat hasil perhitungan LVQ2.1.')
with tabs[4]:
    st.subheader('Prediksi interaktif')
    if ready:
        model_name=st.radio('Model',['SVM','LVQ2.1'],horizontal=True);model=result['models'][model_name]
        mode=st.radio('Jenis peta',['Hasil testing','Grid klasifikasi model'],horizontal=True)
        if mode=='Hasil testing':
            test=samples.iloc[result['test']].copy();pred=result['predictions'][model_name][0]
            detail=st.radio('Warna titik',['Kelas prediksi','Ketepatan prediksi'],horizontal=True)
            test['group']=np.where(pred==1,'Fire','Non-fire') if detail=='Kelas prediksi' else np.where(pred==test.label.to_numpy(),'Benar','Salah')
            st.plotly_chart(map_figure(test,'group',topo,title='Prediksi test set: '+model_name),use_container_width=True,key='test_map')
        else:
            grid_date=st.date_input('Tanggal siklus model',filtered.date.max().date(),key='grid_date',format='DD/MM/YYYY')
            grid=prediction_grid(model,grid_date,land)
            st.plotly_chart(map_figure(grid,'prediction',topo,title='Grid kelas model: '+model_name),use_container_width=True,key='grid_map')
            st.caption('Grid merupakan klasifikasi koordinat dan hari dalam setahun, bukan prediksi cuaca atau ramalan kebakaran. Titik grid bukan observasi satelit.')
            st.download_button('Unduh grid (CSV)',grid.to_csv(index=False).encode(),'ml_grid.csv','text/csv')
        st.subheader('Uji satu koordinat')
        with st.form('single'):
            c1,c2,c3=st.columns(3)
            lat=c1.number_input('Latitude',LAT_MIN,LAT_MAX,0.0,format='%.5f');lon=c2.number_input('Longitude',LON_MIN,LON_MAX,114.5,format='%.5f');dt=c3.date_input('Tanggal',filtered.date.max().date(),format='DD/MM/YYYY')
            predict=st.form_submit_button('Prediksi koordinat')
        if predict:
            if land and not bool(intersects_xy(BORNEO,lon,lat)): st.error('Koordinat berada di luar daratan utama Borneo.')
            else:
                features=make_features(pd.DataFrame({'latitude':[lat],'longitude':[lon],'date':[pd.Timestamp(dt)]}))
                pred=int(model.predict(features)[0]);st.success('Kelas model: '+('Fire (1)' if pred else 'Non-fire (0)'))
                score=float(model.predict_proba(features)[0,1]) if model_name=='SVM' else float(model.decision_function(features)[0])
                st.write(('Skor probabilitas SVM kelas Fire (bukan risiko nyata): ' if model_name=='SVM' else 'Skor selisih jarak LVQ2.1: ')+f'{score:.4f}')
    else: st.warning('Latih kedua model terlebih dahulu.')
with tabs[5]:
    st.subheader('Metodologi & batas interpretasi')
    st.warning('Non-fire adalah pseudo-absence buatan, bukan lokasi yang terbukti bebas kebakaran. Prediksi bukan peringatan kebakaran atau probabilitas risiko nyata.')
    st.markdown('''**Alur:** ZIP → validasi dan deduplikasi → filter wilayah/tanggal → sampling Fire dan Non-fire → encoding musim → stratified split → standardisasi train → SVM/LVQ2.1 → evaluasi test.

**SVM:** SVC dengan kernel RBF secara default, C=1 dan gamma=scale. StandardScaler dipasang hanya pada training. Probabilitas digunakan sebagai skor ROC-AUC.

**LVQ2.1:** prototipe diinisialisasi langsung dari data training per kelas tanpa pretraining. Dua prototipe terdekat (winner dan runner-up) diperbarui hanya jika kelas berbeda, satu kelas sesuai label input, dan R < window. Prototipe kelas benar didekatkan, kelas salah dijauhkan. Learning rate turun secara linear hingga 5% nilai awal. Pilihan jarak Euclidean, Manhattan, dan Minkowski dipakai konsisten saat training dan prediksi. Manhattan dan Minkowski merupakan adaptasi metrik dari LVQ2.1; aturan update tetap sama.

**Keterbatasan:** Non-fire adalah pseudo-absence. Buffer 5 km memakai seluruh deteksi pada periode yang dipilih dan jarak planar pendekatan, bukan verifikasi ketiadaan api. Random split dapat memberi hasil optimistis karena autokorelasi spasial/temporal dan pembentukan label berbasis seluruh data. Tidak mengukur generalisasi masa depan; gunakan holdout spasial/temporal dan label independen untuk studi lanjutan. Fitur tidak mencakup cuaca, FRP atau topografi. Convex Hull hanya overlay historis, bukan fitur training. Tidak ada klaim risiko kebakaran nyata.

**Sumber:** NASA FIRMS VIIRS S-NPP, GSHHS untuk batas daratan, dan OpenTopoMap untuk peta topografi. Parameter sampling dan model dapat disesuaikan melalui panel pengaturan.''')
    st.latex(r'd_E=\sqrt{\sum_j(x_j-w_j)^2},\quad d_M=\sum_j|x_j-w_j|')
    st.latex(r'd_p=\left(\sum_j |x_j-w_j|^p\right)^{1/p},\quad p\geq1')
    st.latex(r'R=\frac{|d_1-d_2|}{d_1+d_2}<\omega')
    st.latex(r'w_j\gets w_j+\alpha(x-w_j)\quad\mathrm{(kelas\ benar)}')
    st.latex(r'w_j\gets w_j-\alpha(x-w_j)\quad\mathrm{(kelas\ salah)}')

st.divider()
st.caption('FireHull-ML | Data: NASA FIRMS VIIRS · Non-fire merupakan pseudo-absence; keluaran bukan peringatan kebakaran.')
