# pipeline_data.py
import numpy as np
import pandas as pd
import re
import pickle
from typing import Dict, List, Union, Tuple

def to_num(value):
    if pd.isna(value):
        return np.nan
    else:
        num_part = str(value).split()[0]
        try:
            return float(num_part)
        except ValueError:
            return np.nan

def extract_torque_features(value):
    """
    Извлекает момент и RPM из строки torque.
    Возвращает кортеж: (torque_nm, torque_rpm)
    """
    if pd.isna(value):
        return np.nan, np.nan
    
    str_value = str(value).lower()
    torque_nm = np.nan
    torque_rpm = np.nan
    
    # Определяем единицы измерения и извлекаем момент
    if 'kgm' in str_value:
        multiplier = 9.8  # преобразуем kgm в Nm
    else:
        multiplier = 1.0  # оставляем Nm
    
    # Ищем все числа в строке
    import re
    numbers = re.findall(r'(\d+\.?\d*)', str_value)
    
    if len(numbers) > 0:
        try:
            # Первое число - обычно момент
            torque_nm = float(numbers[0]) * multiplier
        except:
            torque_nm = np.nan
    
    # 2. Извлекаем RPM (обороты)
    if len(numbers) >= 2:
        # Если есть второе число - это может быть RPM
        try:
            rpm_str = numbers[1]
            # Проверяем, реалистичное ли это значение RPM (обычно 1000-7000)
            rpm_value = float(rpm_str)
            if 500 <= rpm_value <= 8000:
                torque_rpm = rpm_value
        except:
            torque_rpm = np.nan
    
    # 3. Особый случай: если указан диапазон RPM (например, 1750-2750rpm)
    if 'kgm at' in str_value or 'nm at' in str_value:
        # Ищем паттерн диапазона: число-число
        range_match = re.search(r'(\d+\.?\d*)\s*-\s*(\d+\.?\d*)', str_value)
        if range_match:
            try:
                rpm_min = float(range_match.group(1))
                rpm_max = float(range_match.group(2))
                # Берем среднее значение диапазона
                torque_rpm = (rpm_min + rpm_max) / 2
            except:
                pass
    
    return torque_nm, torque_rpm

def get_brand(name):
    if pd.isna(name):
        return 'Unknown'
    brand = str(name).split()[0]
    return brand

def group_rare_brands(brand, rare_brands):
    if brand in rare_brands:
        return 'Other'
    return brand

def business_metric(y_true, y_pred):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    error = np.abs((y_true - y_pred) / y_true)
    per_10 = error <= 0.10

    return np.mean(per_10)

def load_model_artifacts(model_path = 'car_price_model.pickle'):
    with open(model_path, 'rb') as f:
        artifacts = pickle.load(f)
    return artifacts

# пайплайн предобработки новых данных
def preprocess_new_data(new_data, artifacts):
    df = new_data.copy()
    
    for col in ['mileage', 'engine', 'max_power']:
        if col in df.columns:
            df[col] = df[col].apply(to_num)
    
    if 'torque' in df.columns:
        torque_features = df['torque'].apply(lambda x: pd.Series(extract_torque_features(x))
        )
        df['torque_nm'] = torque_features[0]
        df['torque_rpm'] = torque_features[1]
        df = df.drop('torque', axis=1)
    

    if 'name' in df.columns:
        df['brand'] = df['name'].apply(get_brand)
        df['brand'] = df['brand'].apply(lambda x: group_rare_brands(x, artifacts['rare_brands']))
        
        df = df.drop('name', axis=1)
    
    for col, median_val in artifacts['medians'].items():
        if col in df.columns:
            df[col] = df[col].fillna(median_val)
    
    conv = ['engine', 'seats']
    for col in conv:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce').astype('int64')
    
    categorical_cols = [col for col in artifacts['categorical_cols']]
    
    if categorical_cols:
        categorical_data = df[categorical_cols]
        
        encoded_data = artifacts['ohe'].transform(categorical_data)
        encoded_df = pd.DataFrame(encoded_data, columns=artifacts['ohe'].get_feature_names_out(categorical_cols), index=df.index)
        
        df = df.drop(categorical_cols, axis=1)
        df = pd.concat([df, encoded_df], axis=1)
    
    for col in artifacts['feature_names']:
        if col not in df.columns:
            df[col] = 0
    
    df = df[artifacts['feature_names']]
    return df

# функция для предсказания цены с помощью обученной модели
def predict_price(new_data, artifacts = None, model_path = 'car_price_model.pickle'):

    artifacts = load_model_artifacts(model_path)
    processed_data = preprocess_new_data(new_data, artifacts)

    scaled_data = artifacts['scaler'].transform(processed_data)

    predictions = artifacts['model'].predict(scaled_data)
    
    return predictions

# функция возвращающая коэффициенты модели
def get_feature_importance(artifacts: Dict) -> pd.DataFrame:

    coefficients = artifacts['model'].coef_
    feature_names = artifacts['feature_names']
    
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'coefficient': coefficients,
        'abs_coefficient': np.abs(coefficients)
    }).sort_values('abs_coefficient', ascending=False)
    
    return importance_df

