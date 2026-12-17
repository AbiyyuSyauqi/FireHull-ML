import sys
import numpy as np
import pandas as pd
from shapely import intersects_xy
from data import load_data,filter_data,make_samples,BORNEO
from models import LVQ21,distance,train_models,DISTANCES
from visual import map_figure,historical_hull,prediction_grid,confusion_figure,roc_figure


def geometry_tests():
    d=np.array([[3.,4.],[0.,0.],[-3.,-4.]])
    np.testing.assert_allclose(distance(d,'euclidean'),[5,0,5])
    np.testing.assert_allclose(distance(d,'manhattan'),[7,0,7])
    np.testing.assert_allclose(distance(d,'minkowski',3),[91**(1/3),0,91**(1/3)])
    np.testing.assert_allclose(distance(d,'minkowski',1),distance(d,'manhattan'))
    np.testing.assert_allclose(distance(d,'minkowski',2),distance(d,'euclidean'))
    for metric in DISTANCES:
        m=LVQ21(metric=metric)
        m.prototypes_=np.array([[0.,2.],[4.2,2.]])
        m.prototype_labels_=np.array([0,1])
        status,w,r,d1,d2,rel=m._step(np.array([2.,2.]),1,.05)
        assert status=='updated' and (w,r)==(0,1)
        np.testing.assert_allclose([d1,d2,rel],[2,2.2,.2/4.2])
        np.testing.assert_allclose(m.prototypes_,[[-.1,2],[4.09,2]])
        assert m.predict([[2,2]])[0]==1
        m.prototypes_=np.array([[0.,2.],[4.2,2.]])
        status,*_=m._step(np.array([2.,2.]),0,.05)
        assert status=='updated'
        np.testing.assert_allclose(m.prototypes_,[[.1,2],[4.31,2]])
        m.prototypes_=np.array([[0.,0.],[10.,0.]])
        original=m.prototypes_.copy()
        assert m._step(np.array([1.,0.]),0,.05)[0]=='window'
        np.testing.assert_array_equal(m.prototypes_,original)
        m.prototypes_=np.array([[0.,0.],[1.,0.],[5.,0.]])
        m.prototype_labels_=np.array([0,0,1])
        original=m.prototypes_.copy()
        assert m._step(np.array([.5,0.]),0,.05)[0]=='class'
        np.testing.assert_array_equal(m.prototypes_,original)
        m.prototypes_=np.array([[0.,0.],[0.,0.]])
        m.prototype_labels_=np.array([0,1])
        assert m._step(np.array([0.,0.]),0,.05)[0]=='zero'
        np.testing.assert_array_equal(m.prototypes_,np.zeros((2,2)))
        m.prototypes_=np.array([[0.,0.],[5.,0.]])
        m.window=.2
        assert m._step(np.array([2.,0.]),1,.05)[0]=='window'
    print('LULUS: rumus jarak, ekuivalensi p=1/p=2, update winner benar/salah, window, kelas sama, jarak nol.')


def main():
    geometry_tests()
    raw,audit=load_data()
    assert audit['raw']==321611
    df=filter_data(raw,raw.date.min(),raw.date.max(),True)
    assert len(df)==317645
    samples,X,y,attempts=make_samples(df)
    assert X.shape==(10000,4) and y.value_counts().to_dict()=={0:5000,1:5000}
    assert samples.nearest_fire_km.min()>=5
    assert intersects_xy(BORNEO,samples.longitude,samples.latitude).all()
    np.testing.assert_allclose(X.season_sin**2+X.season_cos**2,1)
    repeat,_,_,_=make_samples(df)
    pd.testing.assert_frame_equal(samples,repeat)
    reference=None
    for metric in DISTANCES:
        result=train_models(X,y,metric=metric)
        train,test=result['train'],result['test']
        assert len(train)==7000 and len(test)==3000 and not set(train)&set(test)
        assert y.iloc[train].value_counts().to_dict()=={0:3500,1:3500}
        assert y.iloc[test].value_counts().to_dict()=={0:1500,1:1500}
        if reference is None:
            reference=(train,test,result['predictions']['SVM'][0])
        else:
            for a,b in zip(reference,(train,test,result['predictions']['SVM'][0])):
                np.testing.assert_array_equal(a,b)
        for name,model in result['models'].items():
            np.testing.assert_allclose(model.named_steps['standardscaler'].mean_,X.iloc[train].mean())
            assert len(model.predict(X.iloc[test]))==3000
            assert result['cm'][name].sum()==3000
            assert len(prediction_grid(model,df.date.max()))>0
            confusion_figure(result['cm'][name],name).to_json()
        lvq=result['models']['LVQ2.1'].named_steps['lvq21']
        assert lvq.metric==metric and np.isfinite(lvq.prototypes_).all()
        h=result['history'];assert len(h)==30
        assert (h[['updated_pairs','skip_class','skip_window','skip_zero']].sum(axis=1)==len(train)).all()
        trace=result['trace'];assert trace is not None and trace['relative']<lvq.window
        assert trace['classes'][0]!=trace['classes'][1] and trace['label'] in trace['classes']
        direction=np.where(trace['classes']==trace['label'],1,-1)[:,None]
        np.testing.assert_allclose(trace['after'],trace['before']+direction*trace['alpha']*(trace['x']-trace['before']))
        roc_figure(result['curves']).to_json()
        if '--export' in sys.argv:
            filename='hasil_uji_default.csv' if metric=='euclidean' else f'hasil_uji_{metric}.csv'
            result['metrics'].assign(**result['config']).to_csv(filename,index=False)
        print(metric, result['metrics'].to_string(index=False), sep='\n')
    frame=samples.assign(group=np.where(y==1,'Fire','Non-fire'))
    hull,area,perimeter,count=historical_hull(df,df.date.max())
    assert len(hull)>=3 and area>0 and perimeter>0 and count>0
    for topo in (False,True):map_figure(frame,'group',topo,hull).to_json()
    tiny,Xs,ys,_=make_samples(df,n_fire=50)
    for kernel,metric,p in [('linear','euclidean',3),('poly','manhattan',3),('sigmoid','minkowski',1),('rbf','minkowski',5)]:
        out=train_models(Xs,ys,kernel=kernel,metric=metric,p=p,epochs=5,prototypes=20,window=.5,lr=.2,test_size=.4)
        assert len(out['test'])==40 and np.isfinite(out['metrics'].Accuracy).all()
    print('LULUS: dataset, sampling, split identik, scaler, tiga metrik LVQ2.1, empat kernel, evaluasi, peta dan hull.')


if __name__=='__main__':main()
