"""Research-only HAM10000 dermoscopy demonstrator. No upload is written to disk."""
import os,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
import pandas as pd
import streamlit as st
import torch
from dermavision.constants import CLASSES,DISPLAY_NAMES
from dermavision.uploads import decode_upload,MAX_BYTES
from dermavision.release import load_release,predict_pil
from dermavision.explainability import gradcam,overlay

st.set_page_config(page_title='DermaVision • Research Demo',page_icon='🔬',layout='wide')
st.markdown('''<style>
.stApp {background:linear-gradient(120deg,#f4f7ff 0%,#eefcff 100%)}
.hero {background:linear-gradient(110deg,#101d50,#273a9e,#683fc1);color:white;padding:2rem;border-radius:20px}
.hero h1 {color:white;font-size:2.7rem;margin:0} .hero p {color:#eaf0ff;margin:.4rem 0 0}
</style>''',unsafe_allow_html=True)
st.markdown('<div class="hero"><h1>DermaVision</h1><p>Deep learning skin lesion classification • HAM10000 • AI & Data Science</p></div>',unsafe_allow_html=True)
st.error('RESEARCH / EDUCATION ONLY — Not a medical diagnosis or screening tool. Never use predictions to make healthcare decisions.',icon='⚠️')
st.warning('Dermoscopy images only. Ordinary phone photographs and images outside HAM10000 are not validated. Confidence is NOT a reliable out-of-distribution detector.')
with st.expander('Seven supported categories'):
    for key in CLASSES: st.write(f'**{key.upper()}** — {DISPLAY_NAMES[key]}')

path=os.environ.get('DERMAVISION_RELEASE','artifacts/release.json')
@st.cache_resource(show_spinner='Loading model...')
def resource(path):
    device='cuda' if torch.cuda.is_available() else 'cpu'
    model,manifest=load_release(path,device=device)
    return model,manifest,device

try: model,manifest,device=resource(path)
except (OSError,ValueError,RuntimeError,KeyError) as e:
    st.info('No compatible trained release found. Complete training, validation and release export before using prediction.')
    st.caption(f'Expected model manifest: {path}')
    st.stop()

st.caption(f'Model: {manifest["model_name"]} • Release: {manifest["version"]} • Device: {device}')
upload=st.file_uploader('Upload one dermoscopic PNG/JPEG (max 10 MB)',type=['png','jpg','jpeg'],accept_multiple_files=False)
if upload:
    try:
        if upload.size>MAX_BYTES: raise ValueError('File exceeds 10 MB')
        pil=decode_upload(upload.getvalue(),upload.name)
    except (ValueError,OSError) as exc:
        st.error(f'Image rejected: {exc}')
        st.stop()
    try:
        probabilities,tensor=predict_pil(pil,model,manifest,device)
        top=int(probabilities.argmax()); cls=CLASSES[top]
        low=manifest.get('low_confidence_threshold')
        if low is not None and probabilities.max()<low:
            st.warning('Low-confidence output. This is an uncertainty flag, not proven phone-photo/OOD detection.')
        else: st.info('A high confidence score does not establish image suitability or clinical reliability.')
        t=manifest['mel_threshold']; alert=bool(probabilities[CLASSES.index('mel')]>=t)
        if alert: st.warning('Research MEL threshold flag triggered. This is NOT a medical screening alert.')
        left,right=st.columns(2)
        with left:
            st.subheader('Uploaded image')
            st.image(pil,use_container_width=True)
            st.metric('Highest probability class',cls.upper(),f'{probabilities[top]*100:.1f}%')
        with right:
            st.subheader('All 7 class probabilities')
            table=pd.DataFrame({'Code':[x.upper() for x in CLASSES],
                                'Class':[DISPLAY_NAMES[x] for x in CLASSES],
                                'Probability':[float(x) for x in probabilities]})
            st.dataframe(table.sort_values('Probability',ascending=False),hide_index=True,use_container_width=True)
            st.bar_chart(table.set_index('Code')['Probability'])
            st.caption('Probabilities sum to approximately 1; they are model scores, not medically validated risk estimates.')
        try:
            heat=gradcam(model,manifest['model_name'],tensor,top)
            st.subheader('Grad-CAM • Qualitative explanation only')
            c1,c2=st.columns(2)
            with c1: st.image(pil,caption='Original',use_container_width=True)
            with c2: st.image(overlay(pil,heat),caption=f'Grad-CAM for {cls.upper()} — not clinical evidence',use_container_width=True)
        except (RuntimeError,ValueError) as e:
            st.warning('Grad-CAM unavailable for this prediction.')
    except (RuntimeError,ValueError) as exc:
        st.error('Prediction could not be completed. Check model compatibility and image input.')
