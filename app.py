"""Вебзастосунок. Запуск: python -m streamlit run app.py"""
import streamlit as st
from predictor import load_model, predict, NUMERIC, CATEGORIES, NAMES

st.set_page_config(page_title='CardioRisk — навчальна класифікація',page_icon='🫀',layout='centered')
st.title('Класифікація клінічних показників')
st.caption('UCI Heart Disease · Cleveland · Навчальний прототип')
st.warning('Результат моделі не є медичним діагнозом, оцінкою майбутнього ризику чи рекомендацією щодо лікування. Негативний прогноз не виключає захворювання.')

@st.cache_resource
def get_model():
    return load_model()

try:
    model, metadata = get_model()
except (OSError, ValueError, RuntimeError) as exc:
    st.error(f'Не вдалося завантажити модель: {exc}')
    st.stop()

st.subheader('Вхідні клінічні показники')
st.caption('Введіть значення з результатів обстежень. Межі числових полів відповідають тренувальній вибірці; вони не є медичними нормами.')
values={}
with st.form('patient',clear_on_submit=False):
    col1,col2=st.columns(2)
    defaults={'age':55,'trestbps':130,'chol':240,'thalach':150,'oldpeak':0.8}
    for i,(key,(label,lo,hi,step)) in enumerate(NUMERIC.items()):
        with (col1 if i%2==0 else col2):
            bounds=metadata['numeric_train_ranges'][key]
            if step==1:
                values[key]=st.number_input(label,min_value=int(bounds[0]),max_value=int(bounds[1]),value=int(defaults[key]),step=1,key=key)
            else:
                values[key]=st.number_input(label,min_value=float(bounds[0]),max_value=float(bounds[1]),value=float(defaults[key]),step=0.1,key=key)
    st.markdown('**Категоріальні показники**')
    col1,col2=st.columns(2)
    for i,(key,(label,options)) in enumerate(CATEGORIES.items()):
        with (col1 if i%2==0 else col2):
            values[key]=st.selectbox(label,list(options),format_func=lambda v, opts=options: opts[v],index=None,placeholder='Оберіть значення',key=key)
    submitted=st.form_submit_button('Виконати класифікацію',type='primary',use_container_width=True)
if submitted:
    try:
        label, score=predict(model,metadata,values)
    except (ValueError, RuntimeError) as exc:
        st.error(str(exc))
    else:
        if label==1: st.error('Позитивний прогноз: клас 1 (ознаки наявного захворювання).')
        else: st.info('Негативний прогноз: клас 0 (модель не виявила ознак захворювання).')
        st.caption(f"Оцінка моделі: {score:.4f}; поріг: {metadata['threshold']:.4f}. Це не калібрована ймовірність захворювання.")
with st.expander('Інформація про модель та тестову вибірку'):
    st.write(NAMES[metadata['model']])
    test=metadata['test']
    a,b,c=st.columns(3)
    a.metric('Recall',f"{test['recall']:.1%}"); b.metric('Specificity',f"{test['specificity']:.1%}"); c.metric('ROC-AUC',f"{test['roc_auc']:.3f}")
    st.write(f"Тестова вибірка: {sum(test[k] for k in ['TN','FP','FN','TP'])} запис; FN: {test['FN']}; FP: {test['FP']}.")
    st.caption('Історична вибірка малого обсягу; зовнішню клінічну валідацію не проведено.')
