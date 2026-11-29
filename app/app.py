"""Демо-приложение КР: рекомендация режимов работы колонны К-2 (ЭЛОУ-АВТ).

Загружает артефакты, обученные в notebooks/kr4_full_pipeline.ipynb (data/artifacts.pkl),
и по выбранному технологическому профилю выдаёт топ-K исторических режимов с проверкой
регламента и регулируемым trade-off «качество ↔ энергозатраты».

Запуск: streamlit run app/app.py
"""
from pathlib import Path
import pickle

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / 'data'
K = 5


@st.cache_resource
def load_artifacts():
    with open(DATA_DIR / 'artifacts.pkl', 'rb') as f:
        return pickle.load(f)


@st.cache_data
def load_sensitivity():
    p = DATA_DIR / 'hybrid_energy_sensitivity.csv'
    return pd.read_csv(p) if p.exists() else None


art = load_artifacts()
modes: pd.DataFrame = art['modes']
profiles: pd.DataFrame = art['profiles']
als_score, content_score = art['als_score'], art['content_score']
constraint_pen, energy_pen = art['constraint_pen'], art['energy_pen']
train_mask, weights = art['train_mask'], art['weights']
ALPHA, BETA = weights['alpha'], weights['beta']

st.set_page_config(page_title='Рекомендатель режимов К-2', page_icon='🛢️', layout='wide')

st.title('🛢️ Рекомендатель режимов работы колонны К-2 (ЭЛОУ-АВТ)')
st.caption('Курсовая работа • рекомендательная система на основе ML • направление НИР ОНПЗ: MES')

with st.expander('Как это работает'):
    st.markdown(
        'Система **не рассчитывает режим с нуля** — она ранжирует зафиксированные в истории '
        'режимы по релевантности текущему технологическому профилю. Итоговый скор гибрида:\n\n'
        'score = α·als + β·content − γ·penalty(регламент) − δ·penalty(энергия)\n\n'
        '- **ALS** — матричное разложение «профиль × режим» (персонализация);\n'
        '- **content** — близость условий × накопленная историческая пригодность режима;\n'
        '- **penalty(регламент)** — превышение пределов по сере и налеганию;\n'
        '- **penalty(энергия)** — нормированные энергозатраты (ручка для технолога).\n\n'
        'Данные синтетические: абсолютные значения — учебная демонстрация метода.'
    )

with st.sidebar:
    st.header('Технологический профиль')
    crude = st.selectbox('Тип нефти', sorted(profiles.crude_type.unique()))
    season = st.radio('Сезон', ['summer', 'winter'], format_func=lambda s: 'лето' if s == 'summer' else 'зима')
    target = st.radio('Целевой ассортимент', ['maximize_gasoline', 'maximize_diesel'],
                      format_func=lambda t: 'максимум бензина' if t == 'maximize_gasoline' else 'максимум дизеля')
    prof = profiles[(profiles.crude_type == crude) & (profiles.season == season) &
                    (profiles.target_product == target)].iloc[0]
    st.divider()
    st.header('Веса гибрида')
    gamma = st.slider('γ — штраф за нарушение регламента', 0.0, 1.0, float(weights['gamma']), 0.1)
    delta = st.slider('δ — штраф за энергозатраты', 0.0, 1.0, float(weights['delta']), 0.1)
    k = st.slider('Глубина рекомендации K', 3, 10, K)
    st.caption(f'Веса подобраны по 3-fold CV: α={ALPHA}, β={BETA}')

pid = int(prof.profile_id)
score = (ALPHA * als_score[pid] + BETA * content_score[pid]
         - gamma * constraint_pen[pid] - delta * energy_pen[pid])
score = score.copy()
score[train_mask[pid]] = -np.inf  # режимы, уже применённые профилем в train, исключаем
top = np.argsort(-score)[:k]
rec = modes.iloc[top].copy()

tgt = (rec.gasoline_yield_pct if target == 'maximize_gasoline'
       else rec.light_diesel_yield_pct + rec.heavy_diesel_yield_pct)
tgt_val = prof.target_gasoline_pct if target == 'maximize_gasoline' else prof.target_diesel_pct
rec['в регламенте'] = np.where(((tgt - tgt_val).abs() <= 5) & (rec.overlap_c <= prof.max_overlap_c)
                               & (rec.sulfur_pct <= prof.max_sulfur_pct), '✅', '❌')

st.subheader(f'Профиль #{pid}: {crude} • {"лето" if season == "summer" else "зима"} • '
             f'{"максимум бензина" if target == "maximize_gasoline" else "максимум дизеля"}')
m1, m2, m3, m4 = st.columns(4)
m1.metric('Целевой выход, %', f'{tgt_val:.1f}')
m2.metric('Предел серы, %', f'{prof.max_sulfur_pct:.1f}')
m3.metric('Налегание ≤, °C', f'{prof.max_overlap_c:.0f}')
m4.metric('В регламенте', f'{(rec["в регламенте"] == "✅").sum()}/{k}')

st.markdown('### Топ-K режимов')
show_cols = ['mode_id', 'crude_type', 'season', 'feed_rate_tph', 'feed_temp_c', 'reflux_tph', 'steam_pct',
             'gasoline_yield_pct', 'light_diesel_yield_pct', 'heavy_diesel_yield_pct', 'overlap_c',
             'sulfur_pct', 'energy_mwh_t', 'в регламенте']
st.dataframe(rec[show_cols].round(2), use_container_width=True, hide_index=True)

c1, c2, c3 = st.columns(3)
c1.metric('Доля в регламентном коридоре (топ-K)', f'{(rec["в регламенте"] == "✅").mean():.0%}')
c2.metric('Среднее налегание рекомендаций', f'{rec.overlap_c.mean():.1f} °C')
c3.metric('Средние энергозатраты', f'{rec.energy_mwh_t.mean():.2f} МВт·ч/т')

st.markdown('### Компромисс «качество ↔ энергозатраты»')
sens = load_sensitivity()
if sens is not None:
    chart = sens.set_index('delta')[['precision@5', 'energy_ratio']]
    st.line_chart(chart, x_label='δ — штраф за энергозатраты')
    row = sens.iloc[(sens.delta - delta).abs().argmin()]
    st.caption(f'При δ = {row.delta:.1f}: Precision@5 = {row["precision@5"]:.3f}, '
               f'energy_ratio = {row.energy_ratio:.3f} (из анализа чувствительности)')
else:
    st.info('Файл data/hybrid_energy_sensitivity.csv не найден — запустите ноутбук.')

st.divider()
st.caption('Прототип для направления НИР «MES»: автоматическая идентификация уставок '
           'по дискретным режимам работы установок. Учебная демонстрация на синтетических данных.')