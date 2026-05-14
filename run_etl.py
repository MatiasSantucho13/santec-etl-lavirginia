import os
import pandas as pd
import numpy as np
import yfinance as yf
import requests
from dotenv import load_dotenv
from google.cloud import bigquery
from sklearn.linear_model import LinearRegression

# Cargamos la configuración del .env
load_dotenv()

def validate_data_quality(df):
    """
    Garantiza la integridad de los datos (Punto clave en el aviso de La Virginia).
    """
    print("🔍 Validando calidad de datos...")
    if df.empty:
        raise ValueError("Calidad fallida: El DataFrame está vacío.")
    
    if df['price_usd_lb'].isnull().any():
        print("⚠️ Advertencia: Detectados nulos en precio. Aplicando forward fill...")
        df['price_usd_lb'] = df['price_usd_lb'].ffill()
        
    if (df['costo_ars_lb'] <= 0).any():
        raise ValueError("Calidad fallida: Se detectaron costos menores o iguales a cero.")
    
    print("✅ Calidad de datos verificada.")

def add_predictive_and_statistical_layer(df):
    """
    Aplica modelos de regresión y métricas de volatilidad (Matemática y ML).
    """
    print("🧠 Calculando modelos predictivos y métricas estadísticas...")
    
    # 1. Preparación para Regresión Lineal (Tendencia)
    df = df.sort_values('Date').reset_index(drop=True)
    df['day_index'] = np.arange(len(df))
    
    X = df[['day_index']].values
    y = df['price_usd_lb'].values
    
    # Modelo de tendencia
    model = LinearRegression()
    model.fit(X, y)
    df['tendencia_predicha_usd'] = model.predict(X)
    
    # 2. Volatilidad Estadística (Desviación Estándar móvil de 10 días)
    df['volatilidad_10d'] = df['price_usd_lb'].rolling(window=10).std()
    
    # 3. Media Móvil (Optimización de Inventario)
    df['media_movil_30d'] = df['price_usd_lb'].rolling(window=30).mean()
    
    print("✅ Capa analítica completada.")
    return df

def run_pipeline():
    print("🚀 Iniciando Pipeline Estratégico - La Virginia (Inteligencia de Costos)")

    # --- 1. EXTRACCIÓN ---
    print("📥 Extrayendo datos de fuentes críticas...")
    
    # Dólar Oficial (DolarAPI)
    try:
        headers = {'User-Agent': 'Mozilla/5.0'}
        res = requests.get("https://dolarapi.com/v1/dolares/oficial", headers=headers, timeout=10)
        res.raise_for_status()
        usd_rate = float(res.json()['venta'])
        print(f"✅ Cotización Dólar: ${usd_rate}")
    except Exception as e:
        print(f"❌ Error en Dólar API: {e}")
        return

    # Futuros de Café (Yahoo Finance)
    try:
        coffee_raw = yf.Ticker("KC=F").history(period="1y").reset_index()
        if coffee_raw.empty:
            print("❌ Error: No se obtuvieron datos de café.")
            return
        print("✅ Datos de café obtenidos.")
    except Exception as e:
        print(f"❌ Error en Yahoo Finance: {e}")
        return

    # --- 2. TRANSFORMACIÓN ---
    print("⚙️ Transformando y enriqueciendo datos...")
    df = coffee_raw[['Date', 'Close']].copy()
    df.rename(columns={'Close': 'raw_price_usx'}, inplace=True)
    
    # Conversiones y cálculos base
    df['price_usd_lb'] = df['raw_price_usx'] / 100
    df['Date'] = pd.to_datetime(df['Date']).dt.tz_localize(None)
    df['costo_ars_lb'] = df['price_usd_lb'] * usd_rate
    
    # Inyección de Capas Senior (Calidad y ML)
    validate_data_quality(df)
    df = add_predictive_and_statistical_layer(df)
    
    df['last_update'] = pd.Timestamp.now()

    # --- 3. CARGA A GOOGLE CLOUD (BIGQUERY) ---
    print("☁️ Cargando en Data Warehouse (BigQuery)...")
    try:
        client = bigquery.Client()
        project_id = os.getenv('GCP_PROJECT_ID')
        dataset_id = os.getenv('BQ_DATASET_ID')
        table_id = f"{project_id}.{dataset_id}.costos_cafe_predictivo"
        
        job_config = bigquery.LoadJobConfig(write_disposition="WRITE_TRUNCATE")
        
        job = client.load_table_from_dataframe(df, table_id, job_config=job_config)
        job.result()
        
        print("-" * 50)
        print(f"🔥 PROYECTO FINALIZADO CON ÉXITO")
        print(f"📍 Tabla: {table_id}")
        print(f"📊 Registros procesados: {len(df)}")
        print(f"📈 Tendencia actual: {'Alza' if df['tendencia_predicha_usd'].iloc[-1] > df['tendencia_predicha_usd'].iloc[-5] else 'Baja'}")
        print("-" * 50)
        
    except Exception as e:
        print(f"❌ Error en la carga Cloud: {e}")

if __name__ == "__main__":
    run_pipeline()