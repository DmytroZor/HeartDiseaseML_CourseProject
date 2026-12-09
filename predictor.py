"""Завантаження навченої моделі та класифікація одного запису."""
from pathlib import Path
import json
import math
import joblib
import pandas as pd
import sklearn

ROOT = Path(__file__).resolve().parent
FEATURES = ('age','sex','cp','trestbps','chol','fbs','restecg','thalach','exang','oldpeak','slope','ca','thal')
NUMERIC = {
    'age': ('Вік, років', 29, 77, 1),
    'trestbps': ('Тиск у спокої, мм рт. ст.', 94, 200, 1),
    'chol': ('Холестерин, мг/дл', 126, 564, 1),
    'thalach': ('Максимальна ЧСС, уд./хв', 71, 202, 1),
    'oldpeak': ('Депресія ST при навантаженні', 0.0, 6.2, 0.1),
}
CATEGORIES = {
    'sex': ('Стать (кодування UCI)', {0:'Жіноча',1:'Чоловіча'}),
    'cp': ('Тип болю в грудях', {1:'Типова стенокардія',2:'Атипова стенокардія',3:'Неангінальний біль',4:'Безсимптомний тип'}),
    'fbs': ('Глюкоза натщесерце > 120 мг/дл', {0:'Ні',1:'Так'}),
    'restecg': ('ЕКГ у спокої', {0:'Норма',1:'Аномалія ST–T',2:'Ознаки гіпертрофії лівого шлуночка'}),
    'exang': ('Стенокардія при навантаженні', {0:'Ні',1:'Так'}),
    'slope': ('Нахил ST при піковому навантаженні', {1:'Висхідний',2:'Горизонтальний',3:'Низхідний'}),
    'ca': ('Кількість великих судин за флюороскопією', {0:'0',1:'1',2:'2',3:'3'}),
    'thal': ('Результат перфузійного дослідження', {3:'Норма',6:'Фіксований дефект',7:'Оборотний дефект'}),
}
NAMES={'LR':'Логістична регресія','SVM':'Метод опорних векторів','RF':'Випадковий ліс'}

def validate(values, ranges=None):
    if set(values) != set(FEATURES):
        raise ValueError('Потрібно передати всі 13 ознак без додаткових полів.')
    clean={}
    for key in FEATURES:
        try: value=float(values[key])
        except (ValueError, TypeError) as exc: raise ValueError(f'{key}: потрібне числове значення.') from exc
        if not math.isfinite(value): raise ValueError(f'{key}: потрібне скінченне значення.')
        if key in CATEGORIES:
            if value not in CATEGORIES[key][1]: raise ValueError(f'{key}: недопустима категорія.')
        else:
            _,lo,hi,step=NUMERIC[key]
            if ranges: lo,hi=ranges[key]
            if not lo<=value<=hi: raise ValueError(f'{key}: значення поза діапазоном тренувальної вибірки ({lo}–{hi}).')
            if step==1 and not value.is_integer(): raise ValueError(f'{key}: потрібне ціле число.')
        clean[key]=value
    return pd.DataFrame([clean],columns=FEATURES)

def load_model(directory=ROOT/'models'):
    directory=Path(directory)
    metadata=json.loads((directory/'metadata.json').read_text(encoding='utf-8'))
    if metadata['versions']['scikit-learn']!=sklearn.__version__:
        raise RuntimeError(f"Потрібна версія scikit-learn {metadata['versions']['scikit-learn']}; установлена {sklearn.__version__}.")
    if tuple(metadata['features'])!=FEATURES: raise ValueError('Несумісна схема ознак моделі.')
    if metadata['method'] not in ('predict_proba','decision_function') or not math.isfinite(metadata['threshold']):
        raise ValueError('Некоректна конфігурація прогнозування.')
    model=joblib.load(directory/'best_model.joblib')
    if list(model.classes_)!=[0,1] or tuple(model.feature_names_in_)!=FEATURES:
        raise ValueError('Несумісна навчена модель.')
    return model,metadata

def predict(model, metadata, values):
    frame=validate(values,metadata['numeric_train_ranges'])
    raw=getattr(model,metadata['method'])(frame)
    score=float(raw[0,1] if metadata['method']=='predict_proba' else raw[0])
    if not math.isfinite(score): raise RuntimeError('Модель повернула некоректну оцінку.')
    return int(score>=metadata['threshold']),score
