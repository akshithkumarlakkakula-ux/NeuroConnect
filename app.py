from pathlib import Path
import streamlit as st
import pandas as pd
import numpy as np
import json
R=Path(__file__).parent/'results'
st.set_page_config(page_title='NeuroConnect-ML',layout='wide')
st.title('NeuroConnect-ML')
st.caption('Retrospective research only — not a diagnostic tool.')
page=st.sidebar.radio('Explore',['Multimodal models','Connectivity explorer','Explainability','Statistical analysis','Metadata experiments','Historical results'])
if page=='Multimodal models':
    if (R/'multimodal_metrics.csv').exists():
        d=pd.read_csv(R/'multimodal_metrics.csv'); target=st.selectbox('Target',d.target.unique()); a=d[d.target==target]
        st.bar_chart(a.set_index('model')[['cv_f1','holdout_f1']]); st.dataframe(a)
        st.caption('Original held-out IDs; retrospective evaluation. Bootstrap intervals are conditional on fitted models.')
        st.dataframe(pd.read_csv(R/'multimodal_subgroups.csv'))
    else: st.info('Run multimodal.py to generate results.')
elif page=='Connectivity explorer':
    if (R/'group_matrices.npz').exists():
        import matplotlib.pyplot as plt
        a=np.load(R/'group_matrices.npz'); group=st.selectbox('Group',a.files); m=a[group]
        lim=1 if group!='difference' else max(abs(m).max(),.001)
        fig,ax=plt.subplots(); im=ax.imshow(m,cmap='coolwarm',vmin=-lim,vmax=lim); fig.colorbar(im); st.pyplot(fig)
        i=st.slider('Region A',0,199,0); j=st.slider('Region B',0,199,1); st.metric('Mean connectivity',f'{m[i,j]:.4f}')
        st.image(str(R/'network.png')); st.dataframe(pd.read_csv(R/'edge_tests.csv'))
        st.caption('Development group averages; numbered regions, not anatomical coordinates.')
    else: st.info('Run multimodal.py to generate maps.')
elif page=='Explainability':
    target=st.selectbox('Target',['ADHD_Outcome','Sex_F']); modality=st.radio('Modality',['Metadata','Connectome'])
    prefix='shap_' if modality=='Metadata' else 'edge_shap_'
    if (R/f'{prefix}{target}.png').exists():
        st.image(str(R/f'{prefix}{target}.png')); st.dataframe(pd.read_csv(R/f'{prefix}{target}.csv'))
    st.caption('Global TreeSHAP for XGBoost, not causal evidence or explanations of the entire ensemble.')
elif page=='Statistical analysis':
    st.dataframe(pd.read_csv(R/'association.csv')); st.json(json.loads((R/'statistics.json').read_text())); st.image(str(R/'metadata_heatmap.png'))
elif page=='Metadata experiments':
    st.caption('Earlier v0.2 split, not directly comparable to aligned multimodal results.')
    st.dataframe(pd.read_csv(R/'metrics.csv')); st.image(str(R/'curves.png'))
else:
    st.dataframe(pd.read_csv(R/'original_table1.csv')); st.dataframe(pd.read_csv(R/'original_table2.csv'))
