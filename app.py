# app.py
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns        
from scipy import stats
import numpy as np
from pipeline_data import predict_price, get_feature_importance, load_model_artifacts

st.set_page_config(page_title="Car Price Predictor", layout="wide")

st.title("Car Price Predictor")
st.markdown("---")

# Загрузка модели
@st.cache_resource
def load_model():
    return load_model_artifacts()

artifacts = load_model_artifacts()


# Загрузка данных для EDA 
df_train = pd.read_csv('https://raw.githubusercontent.com/Murcha1990/MLDS_ML_2022/main/Hometasks/HT1/cars_train.csv')

# Статистика
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Средняя цена", f"{df_train['selling_price'].mean():,.0f} INR")
with col2:
    st.metric("Медианная цена", f"{df_train['selling_price'].median():,.0f} INR")
with col3:
    st.metric("Стандартное отклонение", f"{df_train['selling_price'].std():,.0f} INR")
with col4:
    st.metric("Количество авто", len(df_train))

st.header("Основные графики")


# Распределение цен
st.subheader("Распределения цен")
    
fig3, axes = plt.subplots(1, 3, figsize=(18, 5))
        
# Гистограмма с линейной шкалой
axes[0].hist(df_train['selling_price'], bins=50, edgecolor='black', alpha=0.7, color='skyblue')
axes[0].set_xlabel('Цена (INR)')
axes[0].set_ylabel('Количество')
axes[0].set_title('Распределение цен (линейная шкала)')
axes[0].grid(True, alpha=0.3)
        
# Гистограмма с логарифмической шкалой
axes[1].hist(df_train['selling_price'], bins=50, edgecolor='black', alpha=0.7, color='lightcoral')
axes[1].set_xlabel('Цена (INR, логарифмическая шкала)')
axes[1].set_ylabel('Количество')
axes[1].set_title('Распределение цен (log scale)')
axes[1].set_xscale('log')
axes[1].grid(True, alpha=0.3)
        
# Q-Q plot
stats.probplot(df_train['selling_price'], dist="norm", plot=axes[2])
axes[2].set_title('Q-Q plot распределения цен')
axes[2].grid(True, alpha=0.3)
        
plt.tight_layout()
st.pyplot(fig3)

#Влияние категориальных признаков на цену
st.subheader("Влияние категориальных признаков на цену")
    
categorical_cols = ['fuel', 'seller_type', 'transmission', 'owner']

fig2, axes = plt.subplots(2, 2, figsize=(16, 12))
axes = axes.flatten()
        
for idx, col in enumerate(categorical_cols):          
    if col in df_train.columns:

        categories = df_train[col].unique()
        data_to_plot = []
        labels = []
                
        for category in categories:
            prices = df_train[df_train[col] == category]['selling_price']
            if len(prices) > 0:
                data_to_plot.append(prices)
                labels.append(f"{category}\n(n={len(prices)})")
                
        if data_to_plot:
            bp = axes[idx].boxplot(data_to_plot, labels=labels, patch_artist=True)
                    
            colors = plt.cm.Set3(np.linspace(0, 1, len(data_to_plot)))
            for patch, color in zip(bp['boxes'], colors):
                patch.set_facecolor(color)
                    
            axes[idx].set_title(f'Распределение цены по {col}', fontsize=14)
            axes[idx].set_ylabel('Цена (INR)', fontsize=12)
            axes[idx].tick_params(axis='x', rotation=45, labelsize=10)
            axes[idx].grid(True, alpha=0.3, axis='y')
        axes[idx].set_yscale('log')
        

for idx in range(len(categorical_cols), len(axes)):
    axes[idx].set_visible(False)
        
plt.tight_layout()
st.pyplot(fig2)

# Тепловая карта корреляций

st.subheader("Тепловая карта корреляций Пирсона")
numeric_df = df_train.select_dtypes(include=[np.number])

correlation_matrix = numeric_df.corr(method='pearson')
        
fig1, ax1 = plt.subplots(figsize=(14, 12))
sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap='coolwarm', ax=ax1)
ax1.set_title('Тепловая карта корреляций Пирсона', fontsize=16, pad=20)
st.pyplot(fig1)




st.markdown("---")

st.header("Предсказание цены")

# Выбор способа ввода
input_method = st.radio("Выберите способ ввода:", ["Ручной ввод", "Загрузить CSV"])

if input_method == "Ручной ввод":
    col1, col2 = st.columns(2)
    
    with col1:
        name = st.text_input("Модель", "Maruti Swift Dzire VDI")
        year = st.number_input("Год", 2000, 2023, 2014)
        km_driven = st.number_input("Пробег (км)", 0, 1000000, 145500)
        fuel = st.selectbox("Топливо", ["Diesel", "Petrol", "CNG", "LPG"])
    
    with col2:
        transmission = st.selectbox("Коробка", ["Manual", "Automatic"])
        owner = st.selectbox("Владелец", ["First Owner", "Second Owner", "Third Owner", "Fouth & Above Owner", "Test Drive Car"])
        mileage = st.text_input("Расход", "23.4 kmpl")
        seats = st.number_input("Места", 2, 10, 5)
    
    seller_type = st.selectbox("Продавец", ["Individual", "Dealer", "Trustmark Dealer"])
    engine = st.text_input("Двигатель", "1248 CC")
    max_power = st.text_input("Мощность", "74 bhp")
    torque = st.text_input("Крутящий момент", "190Nm@ 2000rpm")
    
    if st.button("Предсказать цену", type="primary"):
        input_data = pd.DataFrame([{
            'name': name, 'year': year, 'km_driven': km_driven,
            'fuel': fuel, 'seller_type': seller_type, 'transmission': transmission,
            'owner': owner, 'mileage': mileage, 'engine': engine,
            'max_power': max_power, 'torque': torque, 'seats': seats
        }])
        
        price = predict_price(input_data, artifacts)[0]
        st.success(f"Предсказанная цена: **{price:,.0f} INR**")

# CSV загрузка
else:  
    uploaded_file = st.file_uploader("Загрузите CSV файл", type="csv")
    
    if uploaded_file is not None:
        df_csv = pd.read_csv(uploaded_file)
        st.write("Первые 5 строк:", df_csv.head())
        
        if st.button("Предсказать для всех"):
            predictions = predict_price(df_csv, artifacts)
            df_csv['predicted_price'] = predictions
            st.success(f"Предсказано {len(predictions)} цен")
                
            st.dataframe(df_csv[['name', 'predicted_price']].head())
                
st.markdown("---")

st.header("Важность признаков модели")

importance_df = get_feature_importance(artifacts)

top_n = st.slider("Количество признаков", 3, 43)
top_features = importance_df.nlargest(top_n, 'abs_coefficient')

fig4, ax5 = plt.subplots(figsize=(10, 6))
colors = ['red' if x < 0 else 'green' for x in top_features['coefficient']]
ax5.barh(top_features['feature'], top_features['coefficient'], color=colors)
ax5.set_xlabel('Коэффициент')
ax5.set_title(f'Топ-{top_n} важных признаков')
ax5.axvline(x=0, color='black', linewidth=0.5)
st.pyplot(fig4)

with st.expander("Показать все коэффициенты"):
    st.dataframe(importance_df.sort_values('abs_coefficient', ascending=False))

# Информация о модели
st.sidebar.header("ℹО модели")
st.sidebar.write(f"Тип: Ridge")
st.sidebar.write(f"Признаков: {len(importance_df)+1}")
st.sidebar.write(f"Alpha: {artifacts.get('best_alpha', 'N/A')}")






