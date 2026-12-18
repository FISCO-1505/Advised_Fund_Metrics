import pandas as pd
import streamlit as st
import plotly.express as px
import matplotlib.pyplot as plt
import io
import datetime as dt
import calendar as cd
import matplotlib.font_manager as fm
from importlib import resources
import Kit_Metricas as kit_metricas

# librerias para el gráfico
import matplotlib.dates as mdates
import numpy as np
import matplotlib.ticker as mtick
from scipy.interpolate import make_interp_spline


from pandas.tseries.offsets import MonthEnd
import warnings
warnings.filterwarnings('ignore')

@st.cache_data(show_spinner=False)
def start_dt(end_date, period, custom_start=None, min_allowed_date='2015-12-03'):
    """
    Determina la fecha de inicio del análisis basada en el periodo seleccionado.

    Parámetros:
    end_date (datetime): Fecha final del reporte.
    period (str): Tipo de periodo (MTD, YTD, 1Y, Since Inception, Custom Date).
    custom_start (datetime, opcional): Fecha manual si el periodo es 'Custom Date'.
    min_allowed_date (str): Límite inferior de datos históricos disponibles.

    Retorna:
    Timestamp/str: La fecha de inicio calculada o un código de error de validación.
    """
    end_dt = pd.to_datetime(end_date)
    min_dt = pd.to_datetime(min_allowed_date)
 
    if period == "Since Inception":
        return None, None
    
    elif period == "Custom Date":
        if custom_start is None:
            # Si no hay fecha seleccionada, devolvemos un error específico
            return "MISSING CUSTOM DATE"
        
        start_date = pd.to_datetime(custom_start)
        start_date_anlisis = start_date
        #cosniderar que se debe de ir un dia habil hacia atras
        
    elif period == "MTD":
        start_date = pd.Timestamp(year=end_dt.year, month=end_dt.month, day=1)#(end_dt.replace(day=1) - pd.Timedelta(days=1))
        start_date_anlisis = start_date - pd.Timedelta(days=1)
        
    elif period == "YTD":
        start_date = pd.Timestamp(year=end_dt.year, month=1, day=1)
        start_date_anlisis = start_date - pd.Timedelta(days=1)
        
    elif period == "1Y":
        start_date = end_dt - pd.DateOffset(years=1) +  pd.Timedelta(days=1)
        start_date_anlisis = start_date - pd.Timedelta(days=1)

    
        
    if start_date < min_dt:
        return "INSUFFICIENT_DATA" ,"Error"

    return start_date, start_date_anlisis

@st.cache_resource(show_spinner=False)
def cargar_datos_excel(_file):
    """
    Lee un archivo Excel y convierte todas sus pestañas en un diccionario de DataFrames.

    Parámetros:
    _file (FileUploader/str): Archivo o ruta del Excel a cargar.

    Retorna:
    dict: Diccionario donde las llaves son los nombres de las hojas y los valores los DataFrames, 
          con limpieza de tipos de datos complejos (listas a strings).
    """
    dict_dfs = pd.read_excel(_file, sheet_name=None)
    
    for sheet in dict_dfs:
        dict_dfs[sheet] = dict_dfs[sheet].map(
            lambda x: str(x) if isinstance(x, list) else x
        )
    return dict_dfs

@st.cache_resource(show_spinner=False)
def validar_estructura_excel(archivo):
    """
    Realiza una auditoría técnica del archivo Excel para asegurar la integridad del modelo.

    Verifica la existencia de hojas obligatorias, columnas específicas por pestaña,
    consistencia de tipos de activos, suma de pesos (100%) y existencia de precios.

    Parámetros:
    archivo (File): Archivo Excel cargado.

    Retorna:
    tuple: (bool, str) donde el booleano indica éxito y el string contiene el mensaje de error.
    """
    try:
        # Cargar el archivo Excel
        xls = pd.ExcelFile(archivo)
        hojas_presentes = xls.sheet_names

        # Validar existencia de hojas mínimas requeridas
        hojas_requeridas = ["Info", "Portfolio Prices", "Prices", "OCWHAUA LX Equity", 
                            "FDAF", "Funds - BMRK", "Weights", "Nominals"]
        
        for hoja in hojas_requeridas:
            if hoja not in hojas_presentes:
                return False, f"Missing sheet: '{hoja}'"

        # --- VALIDACIÓN HOJA: Info ---
        df_info = pd.read_excel(xls, "Info")
        cols_info = ["Type", "Ticker", "Short Name", "Long Name", "Associate Benchmark", "Start Date"]
        if not all(c in df_info.columns for c in cols_info):
            return False, f"Sheet 'Info' must contain columns: {cols_info}"
        
        tipos_permitidos = ["Fund", "Portfolio", "Benchmark", "Index", "Commodity"]
        if not df_info["Type"].isin(tipos_permitidos).all():
            invalidos = df_info[~df_info["Type"].isin(tipos_permitidos)]["Type"].unique()
            return False, f"Sheet 'Info': Invalid values in 'Type' column: {invalidos}"

        # --- VALIDACIÓN HOJA: Portfolio Prices ---
        df_pp = pd.read_excel(xls, "Portfolio Prices")
        if "Date" not in df_pp.columns:
            return False, "Sheet 'Portfolio Prices' must have a 'Date' column."
        
        # Tickers con Start Date < 9/8/2022
        df_info['Start Date'] = pd.to_datetime(df_info['Start Date'])
        fecha_limite = pd.to_datetime("2022-08-09")
        tickers_pp_esperados = df_info[(df_info["Start Date"] < fecha_limite) & (df_info["Type"]=="Portfolio")]["Ticker"].tolist()
        
        for t in tickers_pp_esperados:
            if t not in df_pp.columns:
                return False, f"Sheet 'Portfolio Prices': Missing ticker '{t}' (Start Date < 2022-08-09)."

        # --- VALIDACIÓN HOJA: Prices ---
        df_prices = pd.read_excel(xls, "Prices")

        if df_prices.shape[0 ]== 1:
            return False, f"Sheet 'Prices': The sheet doesn´t have any data"
        
        cols_pre_prices = ["Date", "USGG3M Index"]
        if not all(c in df_prices.columns for c in cols_pre_prices):
            return False, f"Sheet 'Prices' must contain: {cols_pre_prices}"
        
        # Tickers de Info donde Type .isin() [Fund, Index, Commodity] y Ticker no en [OCWHAUA LX Equity, FDAF]
        tipos_prices = ["Fund", "Index", "Commodity"]
        excluidos = ["OCWHAUA LX Equity", "FDAF"]
        tickers_prices_esp = df_info[
            (df_info["Type"].isin(tipos_prices)) & 
            (~df_info["Ticker"].isin(excluidos))
            ]["Ticker"].tolist()

        for t in tickers_prices_esp:
            if t not in df_prices.columns:
                return False, f"Sheet 'Prices': Missing ticker '{t}' based on Type filtering."

        # --- VALIDACIÓN HOJA: OCWHAUA LX Equity ---
        df_oc = pd.read_excel(xls, "OCWHAUA LX Equity")
        if not all(c in df_oc.columns for c in ["Date", "OCWHAUA LX Equity"]):
            return False, "Sheet 'OCWHAUA LX Equity' must have columns 'Date' and 'OCWHAUA LX Equity'."
            
        # --- VALIDACIÓN HOJA: FDAF ---
        df_fdaf = pd.read_excel(xls, "FDAF")
        if not all(c in df_fdaf.columns for c in ["Date", "FDAF"]):
            return False, "Sheet 'FDAF' must have columns 'Date' and 'FDAF'."

        # --- VALIDACIÓN HOJA: Funds - BMRK ---
        df_bmrk = pd.read_excel(xls, "Funds - BMRK")
        cols_bmrk = ["Ticker", "Short Name", "Associate Benchmark", "Start Date"]
        if not all(c in df_bmrk.columns for c in cols_bmrk):
            return False, f"Sheet 'Funds - BMRK' must have columns: {cols_bmrk}"

        # --- VALIDACIÓN HOJA: Weights ---
        df_w = pd.read_excel(xls, "Weights")
        cols_w = ["Benchmark Name", "Component Ticker", "Weights", "Start Date"]
        if not all(c in df_w.columns for c in cols_w):
            return False, f"Sheet 'Weights' must have columns: {cols_w}"
        
        # Agrupación y suma de pesos
        sum_weights = df_w.groupby(["Benchmark Name", "Start Date"])["Weights"].sum()
        if not (sum_weights.round(2) == 100).all():
            error_groups = sum_weights[sum_weights != 100].index.tolist()
            return False, f"Sheet 'Weights': The sum of weights is not 100 in groups: {error_groups}"

        # --- VALIDACIÓN HOJA: Nominals ---
        df_nom = pd.read_excel(xls, "Nominals")
        cols_nom = ["Portfolio", "Ticker", "Start Date", "Nominal", "Type"]
        if not all(c in df_nom.columns for c in cols_nom):
            return False, f"Sheet 'Nominals' must have columns: {cols_nom}"
        
        # Validar que Portfolios de Nominals existan en Tickers de Info (Type == Portfolio)
        portafolios_info = df_info[df_info["Type"] == "Portfolio"]["Ticker"].unique()
        portafolios_nominals = df_nom["Portfolio"].unique()
        
        check_port = pd.Series(portafolios_nominals).isin(portafolios_info)
        if not check_port.all():
            invalid_ports = portafolios_nominals[~check_port]
            return False, f"Sheet 'Nominals': The following portfolios are not registered in 'Info' as 'Portfolio' type: {invalid_ports}"
        
        # --- VALIDACIÓN HOJA: PCE Prices ---
        df_pce = pd.read_excel(xls, "PCE Prices")
        cols_pce = ["Date", "PCE CORE Index"]
        
        # Validar que existan las columnas requeridas
        if not all(c in df_pce.columns for c in cols_pce):
            return False, f"Sheet 'PCE Prices' must have columns: {cols_pce}"

        #Validar que 'Date' venga nativamente como datetime desde Excel (evita TypeError en calendar)
        if not pd.api.types.is_datetime64_any_dtype(df_pce["Date"]):
            return False, "Sheet 'PCE Prices': 'Date' column must be formatted as Date in Excel (not text)."

        #Validar que 'Date' no tenga celdas vacías (NaT)
        if df_pce["Date"].isnull().any():
            return False, "Sheet 'PCE Prices': 'Date' column contains empty/null values."

        # 4. Validar que 'PCE CORE Index' no tenga nulos
        if df_pce["PCE CORE Index"].isnull().any():
            return False, "Sheet 'PCE Prices': 'PCE CORE Index' column contains empty/null values."


        # --- VALIDACIÓN HOJA: Matrix ---
        df_matrix = pd.read_excel(xls, "Matrix")
        cols_matrix = ["Entity", "Fund", "PCE", "Start Date"]
        
        #Validar que existan las columnas requeridas
        if not all(c in df_matrix.columns for c in cols_matrix):
            return False, f"Sheet 'Matrix' must have columns: {cols_matrix}"
        
        # Validar que las columnas clave no contengan valores vacíos (nulos)
        for col_req in ["Entity", "Fund", "PCE", "Start Date"]:
            if df_matrix[col_req].isnull().any():
                return False, f"Sheet 'Matrix': Column '{col_req}' cannot contain empty/null values."
        
        
        return True, None
        

    except Exception as e:
        return False, f"An unexpected error occurred during validation: {str(e)}"

def assets_filter(topic, _data, activate_pills=None):
    """
    Gestiona la interfaz de selección de activos (Pills) y filtra el universo de datos.

    Divide la lógica según el contexto (Fondos, Portafolios o Tabla de Retornos) y 
    ofrece opciones de selección rápida (Custom, All, Manager).

    Parámetros:
    topic (str): El apartado de la app ("Funds", "Portfolio", "Returns Table").
    _data (DataFrame): Información base de los activos (Hoja 'Info').

    Retorna:
    tuple: (nombres_disponibles, activos_seleccionados, mapeo_ticker_nombre).
    """
    if topic == "Returns Table":
        name = "Returns"
        # Para Returns Table solo mostramos Custom y All
        pills_options = [f"Custom {name}", f"All {name}"]
    else:
        name = "Assets" if topic in ["Funds", "Monthly Returns"] else "Portfolio"
        # Para los demás mostramos las 3 opciones
        pills_options = [f"Custom {name}", f"All {name}", f"Manager {name}"]

    # Pills
    if activate_pills:
        pills = f"Custom {name}"
    else:
        pills = st.pills(
            label="Options", 
            label_visibility="collapsed",
            options=pills_options,
            default=pills_options[0],
            key=f"pills_{topic}" # Añadimos key única por seguridad
        )

    #Filtrado del DataFrame según el tipo de activo
    if topic == "Funds":
        df_filtered = _data[(_data["Type"] == "Fund") | (_data['Type'] == 'Commodity')]
    elif topic == "Portfolio":
        df_filtered = _data[_data["Type"] == "Portfolio"]
    elif topic == "Returns Table":
        df_filtered = _data[(_data["Type"] == "Portfolio") & (_data['Ticker'].isin(["Port 6 (Conservative)","Port 7", "Port 8 (BALANCED GROWTH)"]))]
    elif topic == "Monthly Returns":
        df_filtered_funds = _data[(_data["Type"] == "Fund") | (_data['Type'] == 'Commodity')]
        df_filtered_port = _data[_data["Type"] == "Portfolio"]
        df_filtered = pd.concat([df_filtered_port,df_filtered_funds])

        
    
    # Mapeo y lista de nombres
    mapping = dict(zip(df_filtered["Short Name"], df_filtered["Ticker"]))
    assets_names = df_filtered["Short Name"].tolist()
    
    #lista para los fondos y creación de los reportes
    list_mngr_fnds = [
        "Nabucco", "Turandot", "Rothschild Wealth Strategy", "BBVA Strategic Equity",
        "BBVA Absolute Global Trends", "MS Risk Control", "MS Growth"
    ]
    
    assets_selected = []

    if pills == f"Custom {name}":
        assets_selected = []
    
    elif pills == f"All {name}":
        assets_selected = assets_names
        
    elif pills == f"Manager {name}":
        #esta condicional no considera a Returns Table
        if topic == "Funds":
            assets_selected = list_mngr_fnds
        else:
            assets_selected = assets_names[:2]

    return assets_names, assets_selected, mapping, pills

def stats_filter(topic):
    """
    Proporciona los menús de selección para las métricas de las estadísticas.

    Define qué estadísticas están disponibles para Fondos vs. Portafolios y 
    gestiona las preselecciones automáticas según el perfil del usuario.

    Parámetros:
    topic (str): Contexto del análisis ("Funds" o "Portfolio").

    Retorna:
    tuple: (lista_total_stats, lista_stats_seleccionadas).
    """

    stats=[]
    stats_selected=[]

    pills=st.pills(label="Options for funds", label_visibility="collapsed",
                                 options=["Custom Stats","All Stats", "Manager Stats"],
                                 default="Custom Stats",key="pills_stats")

    if topic == "Funds":

        stats=["PX_LAST","% Change","Cumulative","RF","Vol",
                                "Sharpe Ratio","VaR",'Negative Returns',
                                'Downside Deviation', 'Sortino Ratio',
                                'Beta','Treynor Ratio','Daily Active Return',
                                'Tracking Error','Info. Ratio','Alpha','J Alpha',
                                'Correlation','R^2','Drawdown','Max. Drawdown']

        if pills=="Custom Stats":
            stats_selected=None
            
        elif pills=="All Stats":
            stats_selected=stats
            

        elif pills== "Manager Stats":
            stats_selected=["Cumulative","Vol", "Sharpe Ratio","VaR",
                                  'Treynor Ratio','Sortino Ratio','Info. Ratio',
                                  'Tracking Error', 'Beta','Correlation',
                                  'R^2','Max. Drawdown']
       
    
    elif topic== "Portfolio":
        stats=["PX_LAST","% Change","Cumulative","RF","Vol",
                                "Sharpe Ratio","VaR",'Negative Returns',
                                'Downside Deviation', 'Sortino Ratio',
                                'Drawdown','Max. Drawdown']

        if pills=="Custom Stats":
            stats_selected=None
            
        elif pills=="All Stats":
            stats_selected=stats

        elif pills== "Manager Stats":
            stats_selected=["PX_LAST","% Change","Cumulative","RF","Vol",]
    
    

    return stats,stats_selected, pills

def calendar(df, mode):
    """
    Despliega widgets de fecha en Streamlit con validación de disponibilidad de datos.

    Parámetros:
    df (Series/DataFrame): Columna de fechas para determinar los límites (min/max).
    mode (str): "range" para intervalos (Inicio y Fin) o "single" para una fecha única.

    Retorna:
    str/tuple: Fecha(s) seleccionada(s) en formato string o (None, None) si hay error.
    """

    available_dates = pd.to_datetime(df).dt.date.unique()
    min_date = min(available_dates)
    max_date = max(available_dates)

    if mode == "range":
        col1, col2 = st.columns(2)
        
        with col1:
            # st.subheader(":blue[Select the start date]")
            st.markdown("<h3 style='color: #1D59A9;'>Select the start date</h3>", unsafe_allow_html=True)
            start_date = st.date_input(
                "Start date:",
                value=max_date,
                min_value=min_date,
                max_value=max_date,
                key="start_date_input",
                label_visibility="collapsed"
            )
        
        with col2:
            st.markdown("<h3 style='color: #1D59A9;'>Select the end date</h3>", unsafe_allow_html=True)
            end_date = st.date_input(
                "End date:",
                value=max_date,
                min_value=min_date,
                max_value=max_date,
                key="end_date_input",
                label_visibility="collapsed"
            )
        
        # Validaciones
        if start_date not in available_dates or end_date not in available_dates:
            st.warning("⚠️ Warning: One of the selected dates is not available.")
            
        if start_date >= end_date :
            st.error("❌ Error: Start date cannot be after or equal end date.")
            return None, None

        return str(start_date), str(end_date)

    elif mode == "Year-Month":
        #Extraer los periodos (Año-Mes) únicos disponibles en el dataset
        available_periods = sorted(list(set(d.strftime("%Y-%m") for d in available_dates)),reverse=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("<h3 style='color: #1D59A9;'>Select start month</h3>", unsafe_allow_html=True)
            # Por defecto seleccionamos el primer periodo disponible
            start_period = st.selectbox(
                "Start Period",
                options=available_periods,
                index=1 if len(available_periods) > 1 else 0,
                key="start_period_input",
                label_visibility="collapsed"
            )
            
        with col2:
            st.markdown("<h3 style='color: #1D59A9;'>Select end month</h3>", unsafe_allow_html=True)
            # Por defecto seleccionamos el último periodo disponible
            end_period = st.selectbox(
                "End Period",
                options=available_periods,
                index=0,
                key="end_period_input",
                label_visibility="collapsed"
            )
            
        if start_period >= end_period:
            st.error("❌ Error: Start month cannot be after or equal to end month.")
            return None, None, None
            
        #Buscar la fecha real máxima para el periodo final seleccionado
        dates_in_end_period = [d for d in available_dates if d.strftime("%Y-%m") == end_period]
        real_end_date = max(dates_in_end_period) if dates_in_end_period else None

        return start_period, end_period, str(real_end_date)
    
    elif mode == "Year-Month-PCE":
        
        available_dates = (df + MonthEnd(1)).dt.strftime("%B-%y")
        min_date = min(available_dates)

        available_period = available_dates.iloc[::-1]
        st.markdown("<h3 style='color: #1D59A9;'>Select Report Date</h3>", unsafe_allow_html=True)
        end_period = st.selectbox(
            "End Period",
            options=available_period,
            index=0,
            key="end_period_input",
            label_visibility="collapsed"
        )
        
        if min_date >= end_period:
            st.error("❌ Error: Start month cannot be after or equal to end month.")
            return None, None, None

        return end_period
    
    else:
        # Fecha Única (solo al fecha final)
        st.markdown("<h3 style='color: #1D59A9;'>Select the end date</h3>", unsafe_allow_html=True)
        selected_date = st.date_input(
            "Select the end date",
            value=max_date,
            min_value=min_date,
            max_value=max_date,
            key="single_date_input",
            label_visibility="collapsed"
            # value=None
        )
        
        if selected_date not in available_dates:
            st.error("❌ Error: The selected date is not available: Please select another one.")
            return None
        
        return str(selected_date)

@st.cache_data(show_spinner=False)
def graficos_interactivos(df_metrics, df_prices, stats_to_plot, periodicity,
                          ticker_map,dict_formatos,returns,key_suffix=""):
    """
     Función auxiliar para generar gráficos de barras para métricas
     y gráfico de líneas para precios.
    """
    st.divider()
    #lista de las variables que se excluyen para graficar la métrica correspondiente
    blacklist = [
        "PX_LAST", "% Change", "Negative Returns", "RF", 
        "Daily Active Return", "Drawdown", "Real Date"
    ]

    #extracción de los nombres cortos del ticker correspondiente
    map_names = {v: k for k, v in ticker_map.items()}
    
    # Renombrar columnas e indices con los nombres
    df_prices = df_prices.rename(columns=map_names)
    df_metrics = df_metrics.rename(index=map_names)
    returns = returns.rename(columns=map_names)
    
    st.write("### Historical Price Evolution")
    # Primer precio válido para evitar NaN en aquellos fondos que iniciaron después
    first_valid_prices = df_prices.apply(lambda x: x.dropna().iloc[0] if not x.dropna().empty else 1)

    prices_norm = (df_prices / first_valid_prices) * 100
    fig_line = px.line(prices_norm, x=prices_norm.index, y=prices_norm.columns,
                       labels={'value': 'Normalized Price', 'Date': 'Date'},
                       title=f"Price of {periodicity}")
    fig_line.update_traces(connectgaps=True)
    fig_line.update_layout(hovermode="x unified", legend_title="Assets")
    
    st.plotly_chart(fig_line, width="stretch", key=f"line_{key_suffix}")

    if stats_to_plot:
        st.write("### Key Metrics Comparison")

        # Bucle para generar los gráficos
        for stat in stats_to_plot:
            if stat in df_metrics.columns and stat in dict_formatos and stat not in blacklist:
                # Extraer formato limpio para Plotly (ej: "{:.2%}" -> ".2%")
                raw_fmt = dict_formatos[stat]
                clean_fmt = raw_fmt.replace("{:", "").replace("}", "")

                fig_bar = px.bar(df_metrics, x=df_metrics.index, y=stat,
                                text_auto=clean_fmt,
                                title=f"Metric: Correlation by its Benchmark " if stat == "Correlation" else f"Metric: {stat}",
                                color=df_metrics.index,
                                color_discrete_sequence=px.colors.qualitative.Prism)
                
                # Ajuste de escala en el eje Y si es porcentaje
                if "%" in clean_fmt:
                    fig_bar.update_layout(yaxis_tickformat='.1%')

                fig_bar.update_layout(
                    xaxis_title="Assets",
                    yaxis_title="Value",
                    legend_title="Assets",
                    bargap=.25)
                
                st.plotly_chart(fig_bar,width="stretch", key=f"bar_{stat}_{key_suffix}")
    
    # --- MATRIZ DE CORRELACIÓN ---
    st.write("### Correlation Matrix per Asset")

    if not returns.empty:
        corr_matrix = returns.corr()
        fig_heatmap = px.imshow(corr_matrix,
                                text_auto=".2f",
                                color_continuous_scale='RdBu_r',
                                zmin=-1, zmax=1, # Escala estándar de correlación
                                height=650, # Ajusta este valor para el tamaño total del gráfico
                                aspect="equal", # Mantiene las celdas cuadradas
                                title="")

        # MOVER LA BARRA DE COLOR (LEYENDA) HACIA ABAJO
        fig_heatmap.update_layout(
            coloraxis_colorbar=dict(
                title="Corr",
                thicknessmode="pixels", 
                thickness=15,    # Ancho de la barra de color
                xpad=5,          # <--- AQUÍ: Espacio entre matriz y leyenda (5px es muy poco)
                lenmode="fraction", 
                len=0.8,         # Qué tan larga es la barra (0.8 = 80% del alto)
            ),
            margin=dict(l=50, r=10, t=50, b=50)
        )

        st.plotly_chart(fig_heatmap,width="stretch", key=f"heat_{key_suffix}")

# -- Funciones para generar los cálculos de los benchmarks
@st.cache_data
def calculus_bmrk(_data):
    """
    Calcula los retornos y niveles de precio para los Benchmarks del modelo.

    Realiza el rebalanceo histórico de pesos basado en las fechas de inicio, 
    calcula el retorno ponderado de los componentes.

    Parámetros:
    _data (dict): Diccionario con DataFrames de 'Prices' y 'Weights'.

    Retorna:
    tuple: (returns_bmrk, px_last, returns_bmrk_z) 
           Retornos con NaNs, Precios acumulados y Retornos con ceros.
    """
    df_prices = _data['Prices'].set_index('Date')
    df_weights = _data['Weights'].copy()
    
    if df_weights['Weights'].max() > 1:
        df_weights['Weights'] = df_weights['Weights'] / 100

    dict_bmks_returns = {}

    for bmk_name in df_weights['Benchmark Name'].unique():
        w_sub = df_weights[df_weights['Benchmark Name'] == bmk_name]
        w_pivot = w_sub.pivot_table(
                    index='Start Date', 
                    columns='Component Ticker', 
                    values='Weights', 
                    aggfunc='sum'
                    )   
        
        # Pesos alineados
        w_aligned = w_pivot.reindex(df_prices.index).ffill().shift(1)
        
        # Retornos de componentes sin fillna (mantener NaNs originales)
        comp_tickers = w_pivot.columns
        comp_returns = df_prices[comp_tickers].ffill().pct_change() 
        
        # Cálculo del Benchmark:
        dict_bmks_returns[bmk_name] = (comp_returns * w_aligned).sum(axis=1, min_count=1)

    # Retornos con NaNs (Para Volatilidad, Sharpe, Beta, Tracking Error)
    returns_bmrk = pd.DataFrame(dict_bmks_returns)
    
    # Retornos con Zeros (Para Precios e Índices acumulados)
    returns_bmrk_z = returns_bmrk.fillna(0)
    
    #Precios Acumulados (Basados en los retornos con ceros)
    px_last = 100000 * (1 + returns_bmrk_z).cumprod()
    
    return returns_bmrk, px_last, returns_bmrk_z

@st.cache_data
def bmrk_aux_funds(df_funds_bmrk, returns_bmrk, fecha_fin):
    """
    Construye una matriz de benchmarks personalizada para cada fondo.

    Mapea el benchmark asociado a cada ticker a lo largo del tiempo, permitiendo 
    cambios históricos de índice de referencia (seguimiento dinámico).

    Parámetros:
    df_funds_bmrk (DataFrame): Mapeo de Tickers y sus Benchmarks asociados.
    returns_bmrk (DataFrame): Matriz global de retornos de benchmarks.
    fecha_fin (datetime): Fecha de corte para el reporte.

    Retorna:
    DataFrame: Matriz donde cada columna es el benchmark correspondiente a ese fondo.
    """
    all_bmrk_mapped = pd.DataFrame(index=returns_bmrk.index)
    
    for ticker in df_funds_bmrk['Ticker'].unique():
        # Historial de benchmarks para este fondo
        hist = df_funds_bmrk[df_funds_bmrk['Ticker'] == ticker].sort_values('Start Date')
        serie_fondo = pd.Series(index=returns_bmrk.index, dtype=float)
        
        for _, row in hist.iterrows():
            bmk = row['Associate Benchmark']
            start = row['Start Date']
            if bmk in returns_bmrk.columns:
                serie_fondo.loc[start:] = returns_bmrk[bmk].loc[start:]
        
        all_bmrk_mapped[ticker] = serie_fondo
        
    return all_bmrk_mapped.loc[:fecha_fin]

# -- Funciones de tablas de rendimientos --
@st.cache_data
def portfolio_Prices(df_prices_funds,df_fixed_portfolios,df_nominals):
    """
    Genera la serie de precios histórica de los portafolios (Standard y Combo).

    Combina precios históricos fijos con un cálculo dinámico basado en 
    unidades nominales. Soporta jerarquía de "portafolio de portafolios",
    pero no aplica ya que no es requerido para la herramienta.

    Parámetros:
    df_prices_funds (DataFrame): Precios de los fondos subyacentes.
    df_fixed_portfolios (DataFrame): Precios históricos precargados.
    df_nominals (DataFrame): Unidades nominales por activo y fecha.

    Retorna:
    DataFrame: Matriz de precios final para todos los portafolios calculados.
    """
    dict_portfolios_px = {}

    #es importante ejecutar primero la jerarquia Standar para posteriormente generar
    #los portafolios de portafolios (Combo)
    execution_order = ['Standard','Combo']

    for p_type in execution_order:
        #filtramos los portafolios según el tipo de este nivel
        ports_in_level = df_nominals[df_nominals['Type'] == p_type]['Portfolio'].unique()

        for port_name in ports_in_level:
            
            #portafolio actual en el bucle
            df_port_config = df_nominals[df_nominals['Portfolio'] == port_name]
            
            nom_pivot = df_port_config.pivot_table(
                index='Start Date', 
                columns='Ticker', 
                values='Nominal', 
                aggfunc='sum'
            )
            
            # Si es Standard usa los precios de los fondos, si es Combo, usa los ya calculados en dict_portfolios_px
            if p_type == 'Standard':
                source_prices = df_prices_funds
            else:
                # Combinamos precios de fondos y portafolios calculados para que el 
                # en caso de ser portafolio de portafolios (Combo) encuentre sus Tickers de los portafolios
                source_prices = pd.concat([df_prices_funds, pd.DataFrame(dict_portfolios_px)], axis=1)

            # Identificar los tickers que pertenecen al portafolio (ordenados según el pivot)
            comp_tickers = nom_pivot.columns.tolist()
            
            # Filtramos y ordenamos la fuente de precios para que coincida EXACTAMENTE
            #hacemos ffill a los precios de los fondos, para obtener info en el 
            #precio del portafolio
            source_prices_ordered = source_prices.loc[:,comp_tickers].ffill()
            
            # Alineamos los nominales al índice de tiempo de los precios
            nom_aligned = nom_pivot.reindex(source_prices_ordered.index).ffill()
            
            # Multiplicamos la matriz de precios (de fondos o portafolios) por la matriz de nominales
            #considerando que la matriz de precios y de nominales están ordenados por las mismas columnas
            px_dynamic = (source_prices_ordered[comp_tickers] * nom_aligned).sum(axis=1, min_count=1)

            #Integración del nuevo cálculo con el Histórico Fijo
            if port_name in df_fixed_portfolios.columns:
                serie_fija = df_fixed_portfolios[port_name].dropna()
                
                #primera fecha de nominales
                start_calc_dt = nom_pivot.index.min()
                
                #Recortamos la serie fija para que termine un día antes del inicio de los nominales
                serie_fija_trimmed = serie_fija[serie_fija.index < start_calc_dt]
                
                # Histórico + Dinámico (cálculo de suma producto)
                full_series = pd.concat([serie_fija_trimmed, px_dynamic[px_dynamic.index >= start_calc_dt]])
            else:
                # Si no existe en la hoja de fijos, el precio es 100% el cálculo dinámico
                full_series = px_dynamic
                
            dict_portfolios_px[port_name] = full_series

    df_final_px = pd.DataFrame(dict_portfolios_px)
    
    return df_final_px

def generar_grafico_linea_suave(df_port, df_bmrk, nombre_port):
    """
    Crea una gráfica comparativa estilizada entre el portafolio y su benchmark.

    Aplica una interpolación (spline) para suavizar las líneas y configura 
    estéticamente los ejes y leyendas según el perfil del portafolio (6, 7 u 8).

    Parámetros:
    df_port (Series): Retornos acumulados del portafolio.
    df_bmrk (Series): Retornos acumulados del benchmark.
    nombre_port (str): Ticker del portafolio para determinar el título.

    Retorna:
    BytesIO: Buffer de imagen en formato PNG.
    """
    plt.switch_backend('Agg')
    fecha=pd.to_datetime(df_port.index[-1])

    # Lectura del archivo para tipografía 
    ruta_font = resources.files("FISCO_Sources.Fonts").joinpath("Lato-Light.ttf")

    prop_fuente = fm.FontProperties(fname=ruta_font)
    fm.fontManager.addfont(ruta_font)
    plt.rcParams['font.family'] = prop_fuente.get_name()

    if nombre_port[5:6] == "6":
        titulo = "Portafolio Conservador (Port-6)"
        subtitulo = f"{fecha.year} YTD"#cambiar a tomar la fecha año
        legend_indice = "Portafolio Conservador (Port-6)"
        legend_bmrk = "Indice de Referencia (20% Renta Variable/80% Renta Fija)"
    elif nombre_port[5:6] == "7":
        titulo = "Portafolio Balanceado (Port-7)"
        subtitulo = f"{fecha.year} YTD"#cambiar a tomar la fecha año
        legend_indice = "Portafolio Conservador (Port-7)"
        legend_bmrk = "Indice de Referencia (40% Renta Variable/60% Renta Fija)"

    elif nombre_port[5:6] == "8":
        titulo = "Portafolio Crecimiento Balanceado (Port-8)"
        subtitulo = f"{fecha.year} YTD"#cambiar a tomar la fecha año
        legend_indice = "Portafolio Crecimiento Balanceado (Port-8)"
        legend_bmrk = "Indice de Referencia (60% Renta Variable/40% Renta Fija)"

    fig, ax = plt.subplots(figsize=(12, 4))

    def suavizar_datos(df):
        x = mdates.date2num(df.index)
        y = df.values*100
        x_new = np.linspace(x.min(), x.max(), 300) 
        spl = make_interp_spline(x, y, k=2)
        y_smooth = spl(x_new)
        return x_new, y_smooth

    # 1. Graficar datos suavizados (se inserta un cero para que el gráfico comience desde cero)
    fecha_inicio = df_port.index.min() - pd.Timedelta(days=1)
    df_port_graf = pd.concat([pd.Series([0.0], index=[fecha_inicio]), df_port])

    x_p, y_p = suavizar_datos(df_port_graf)
    ax.plot(x_p, y_p, color='#203764', label=legend_indice, linewidth=2.2, antialiased=True, zorder=3)
    
    if df_bmrk is not None:
        df_bmrk_graf = pd.concat([pd.Series([0.0], index=[fecha_inicio]), df_bmrk])
        x_b, y_b = suavizar_datos(df_bmrk_graf)
        ax.plot(x_b, y_b, color='#D3D3D3', label=legend_bmrk, linewidth=1.5, alpha=0.8, zorder=2)

    # Eliminar el espacio vacío al inicio y al final del eje X
    ax.margins(x=0.015)

    # 2. Resaltar el eje 0 (Línea de base)
    ax.axhline(0, color='#808080', linewidth=1.2, zorder=1) # Gris medio

    # 3. Formato del Eje Y (Porcentaje con 1 decimal)
    # Si tus datos ya están en formato 10.5 (para 10.5%), usa esto:
    ax.yaxis.set_major_formatter(mtick.FormatStrFormatter('%.1f%%'))
    # Si tus datos están en 0.105 para 10.5%, usa: mtick.PercentFormatter(1.0, decimals=1)

    # 4. Formato del Eje X (Intervalo en días dinámico según tamaño de imagen y rango)
    ancho_fig = fig.get_size_inches()[0]
    max_etiquetas = int(ancho_fig * 2.6)  # ~19 etiquetas máximo en ancho 12 (sube o baja este 1.8)

    # Calculamos el total de días reales entre el inicio y el fin
    dias_totales = (df_port.index.max() - df_port.index.min()).days

    # Calculamos cada cuántos días poner una etiqueta para no pasar max_etiquetas
    intervalo_dias = max(1, int(np.ceil(dias_totales / max_etiquetas)))

    ax.xaxis.set_major_locator(mdates.DayLocator(interval=intervalo_dias))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%d-%b'))

    # Inclinación ligera de las fechas
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")

    # 5. Colores de los ejes y etiquetas en Gris
    color_gris = '#666666'
    ax.tick_params(axis='both', colors=color_gris, labelsize=11) # Números en gris
    ax.spines['bottom'].set_color(color_gris) # Línea del eje X en gris
    ax.spines['left'].set_color(color_gris)   # Línea del eje Y en gris

    # Estética final
    ax.set_title(f"{titulo} {subtitulo}", fontsize=14, fontweight='normal', color='#0073C6', pad=15)
    ax.legend(loc='upper left', frameon=False, fontsize=11)
    
    
    # Quitar marcos innecesarios
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='y', linestyle='--', alpha=0.2, color=color_gris)

    plt.tight_layout()

    # Guardar en buffer
    imgdata = io.BytesIO()
    fig.savefig(imgdata, format='png', dpi=130, bbox_inches='tight') # bbox_inches evita que se corten las fechas inclinadas
    plt.close(fig)
    imgdata.seek(0)
    
    return imgdata

@st.cache_data(show_spinner=False)
def crear_excel(large_name_port,cols_name,total_portafolio,start_prices, final_prices,
                allocation,port,prices,img_buffer,
                df_ocw,df_dfaf,start_dt_ocw,start_dt_dfaf):
    """
    Genera un reporte profesional en Excel con el resumen del portafolio.

    Construye una hoja de cálculo con formatos financieros, tablas de 
    rendimiento YTD, desglose de fondos alternativos e inserta el gráfico 
    comparativo generado previamente.

    Parámetros:
    large_name_port (dict): Mapeo de Tickers a nombres largos.
    cols_name (list): Lista de fondos a incluir en la tabla principal.
    total_portafolio (float): Rendimiento acumulado total del portafolio.
    ... (otros parámetros): Precios de inicio, fin, alocación e imágenes.

    Retorna:
    bytes: Contenido del archivo Excel listo para descargar.
    """
    
    output = io.BytesIO()
    
    if port[5:6] == "6":
        titulo = "PORTAFOLIO CONSERVADOR"
        subtitulo = "(Port-6)"
        tipo_sub = "Conservador"
    elif port[5:6] == "7":
        titulo = "PORTAFOLIO BALANCEADO"
        subtitulo = "(Port-7)"
        tipo_sub = "Balanceado"
    elif port[5:6] == "8":
        titulo = "PORTAFOLIO CRECIMIENTO"
        subtitulo = "BALANCEADO (Port-8)"
        tipo_sub = "Crecimiento Balanceado"

    options = {'nan_inf_to_errors': True}
    with pd.ExcelWriter(output, engine="xlsxwriter", engine_kwargs={'options': options}) as writer:
        workbook = writer.book
        worksheet = workbook.add_worksheet("Portfolio",)

        # --- TUS FORMATOS ---
        money = {"num_format": "_-$* #,##0.00_-", "font_name":"Lato Light", "align":"center", "valign":"vcenter"}

        pct = {"num_format": '0.00%', "font_name":"Lato Light","align":"center", "valign":"vcenter"}
        
        header = {"align":"left", "valign":"vcenter", "font_name":"Lato Light",
                "font_size":11,"bg_color":"#FFFFFF", "font_color":"#000000", "bold":True,
                                            "text_wrap":True}
        
        funds = {"align":"left", "valign":"vcenter", "font_name":"Lato Light","font_size":11}
        
        format_text = workbook.add_format({"align":"left", "valign":"vcenter", "font_name":"Lato Light",
                                           "font_size":10, "italic":True})

        format_money = workbook.add_format(money)

        format_money_2 = workbook.add_format({**money, "top": 1, "bottom": 1})

        format_pct = workbook.add_format(pct)

        format_pct_2 = workbook.add_format({**pct, "top": 1, "bottom": 1})

        format_header = workbook.add_format(header)

        format_header_2 = workbook.add_format({**header, "bottom": 1})

        format_funds = workbook.add_format(funds)

        format_funds_2 = workbook.add_format({**funds,"top": 1, "bottom": 1})

        format_title = workbook.add_format({"align":"center", "valign":"vcenter", "font_name":"Lato Light",
                                            "font_size":11, "font_color":"#FFFFFF", "bg_color":"#203764",
                                            "bold":True,"text_wrap": True})

        format_background = workbook.add_format({"align":"right", "valign":"vcenter", "font_name":"Lato Light",
                                                "font_size":11, "font_color":"#000000","bg_color":"#D9D9D9", "bold":True})
        
        format_date =workbook.add_format({"num_format": "dd/mm/yyyy","align": "center","valign": "vcenter","font_name": "Lato Light",
                                        "font_size":11, "font_color":"#FFFFFF", "bg_color":"#203764"})
        
        format_total_pct = workbook.add_format({"num_format": '0.00%', "font_name":"Lato Light",
                                                "align":"center","valign":"vcenter","font_color":"#000000","bg_color":"#D9D9D9", "bold":True})


        # --- DISEÑO ---
        worksheet.hide_gridlines(2)

        for i,fund in enumerate(cols_name):
            # se extrea el nombre del fondo, si no existe se pone el del ticker
            nombre_fondo = large_name_port.get(fund, fund)

            # -- Fondos --
            worksheet.write(7+i,3,nombre_fondo,format_funds)

            # -- Fecha inicio --
            # worksheet.write(6,4,start_prices.index,format_date)
            worksheet.write(7+i,4,start_prices[fund].iloc[0],format_money)

            # -- Fecha fin --
            # worksheet.write(6,5,final_prices.index,format_date)
            worksheet.write(7+i,5,final_prices[fund].iloc[0],format_money)

            # -- Rendimiento --
            # worksheet.write(6,6,final_prices.index,format_date)
            worksheet.write(7+i,6,(final_prices[fund].iloc[0]/start_prices[fund].iloc[0])-1,format_pct)

            # -- Allocation --
            worksheet.write(7+i,8,allocation[fund].iloc[0],format_pct)

        # -- Fecha inicio --
        worksheet.write(6,4,start_prices.index[0],format_date)
        # -- Fecha fin --
        worksheet.write(6,5,final_prices.index[0],format_date)
        # -- Rendimiento --
        worksheet.write(6,6,final_prices.index[0],format_date)
    
        # -- Allocation --
        worksheet.merge_range("I6:I7","% \nAsignación",format_title)

        worksheet.write(5,3, titulo, format_header)
        worksheet.write(6,3, subtitulo, format_header_2)
        
        worksheet.merge_range("E6:F6", "NAV", format_title)
        worksheet.write(5,6, "Rendimiento YTD", format_title)
        
        worksheet.merge_range(f"D{7+len(cols_name)+1}:F{7+len(cols_name)+1}",f"Rendimiento YTD - Perfil {tipo_sub}", format_background)
        worksheet.write(7+len(cols_name),6,total_portafolio,format_total_pct)
        worksheet.write(7+len(cols_name),8,allocation.iloc[0].sum(),format_total_pct)
        worksheet.write(7+len(cols_name)+1,3,"Estos fondos tienen NAVs diarios.",format_text)

        #Fondos alternativos
        worksheet.write(7+len(cols_name)+3,3,"FONDOS ALTERNATIVOS",format_header)
        
        fondos_fijos = [
            {"ticker": "OCWHAUA LX Equity", "nombre": "Wilshire - Hedged Opportunities - USD"},
            {"ticker": "WELSTGD SW EQUITY", "nombre": "Wealth Strategy Gold Fund- USD"},
            {"ticker": "FDAF", "nombre": "Finaccess Digital Assets Fund (FDAF) "}
        ]

        fila_inicio_bloque = 7 + len(cols_name) + 4

        for i, fondo in enumerate(fondos_fijos):
            ticker = fondo["ticker"]
            nombre = fondo["nombre"]
            
            row_fecha = fila_inicio_bloque + (i * 4)
            row_valor = fila_inicio_bloque + (i * 4) + 1
            
            if ticker == "OCWHAUA LX Equity":
                p_min = df_ocw[ticker].loc[start_dt_ocw]
                p_max = df_ocw[ticker].iloc[-1]
                f_min = start_dt_ocw 
                f_max = df_ocw.index[-1]
                
            elif ticker == "FDAF":
                p_min = df_dfaf[ticker].loc[start_dt_dfaf]
                p_max = df_dfaf[ticker].iloc[-1]
                f_min = start_dt_dfaf
                f_max = df_dfaf.index[-1]

            else:
                p_min = prices[ticker].loc[prices.index.min()]
                p_max = prices[ticker].loc[prices.index.max()]
                f_min = prices[ticker].index.min()
                f_max = prices[ticker].index.max()
            
            worksheet.write(row_valor, 3, nombre, format_funds_2)

            worksheet.write(row_fecha, 4, f_min, format_date)
            worksheet.write(row_valor, 4, p_min, format_money_2)

            worksheet.write(row_fecha, 5, f_max, format_date)
            worksheet.write(row_valor, 5, p_max, format_money_2)

            worksheet.write(row_fecha, 6, f_max, format_date)
            worksheet.write(row_valor, 6, (p_max / p_min) - 1, format_pct_2)

        worksheet.write(7+len(cols_name)+6,3,"Este fondo tiene NAV oficial trimestral proporcionado dentro de los 60 días posteriores al fin del trimestre.",format_text)
        worksheet.write(7+len(cols_name)+10,3,"Este fondo tiene NAV diario.",format_text)
        worksheet.write(7+len(cols_name)+14,3,"Este fondo tiene NAV oficial mensual proporcionado dentro de los 15 días posteriores al fin de cada mes.",format_text)

        # # --- INSERTAR EL GRÁFICO ---
        worksheet.insert_image(2, 11, f"graph_{port}.png", {'image_data': img_buffer})

        # Ajustar ancho de columnas
        worksheet.set_column("D:D", 38)
        worksheet.set_column("E:F", 14)
        worksheet.set_column("G:G", 19)
        worksheet.set_column("H:H", 3)
        worksheet.set_column("I:I", 12)
        
    #Extraer los datos del buffer
    data = output.getvalue()
    return data

# -- Funciones de crear excel de las fondos --
@st.cache_data
def formato_santander(funds_cmmdty):
    """
    Genera un archivo Excel con el diseño institucional de Santander.
    Configura métricas para los fondos Nabucco y Turandot en una estructura 
    de filas paralelas con tramas decorativas y formatos de porcentaje/numéricos.
    """
    output = io.BytesIO()

    options = {'nan_inf_to_errors': True}
    with pd.ExcelWriter(output, engine="xlsxwriter", engine_kwargs={'options': options}) as writer:
        workbook = writer.book
        worksheet = workbook.add_worksheet("Santander")

        # --- TUS FORMATOS ---
        num = workbook.add_format({"num_format": "_-#,##0.00_-", "font_name":"Lato Light", 
                                            "align":"center", "valign":"vcenter"})

        pct = workbook.add_format({"num_format": '0.00%', "font_name":"Lato Light",
                                        "align":"center", "valign":"vcenter"})
        
        header = {"align":"left", "valign":"vcenter", "font_name":"Lato Light",
                                            "font_size":11,"bg_color":"#FFFFFF", "font_color":"#000000", "bold":True,
                                            }
        format_header = workbook.add_format(header)

        format_title = workbook.add_format({"align":"center", "valign":"vcenter", "font_name":"Lato Light",
                                            "font_size":11, "font_color":"#000000", "bg_color":"#DDEBF7",
                                            "bold":True,"text_wrap": True,"bottom": 5,"bottom_color": "#BFBFBF","bold":True})

        format_trama = workbook.add_format({"pattern": 14})

            # --- DISEÑO ---
        
        worksheet.hide_gridlines(2)

        for i in range(15):
             # -- linea de trama --
            worksheet.write(7,i,"",format_trama)

        worksheet.write(0,0,"SAN - Nabucco USD",format_header)
        worksheet.write(2,1,"Statistics",format_header)
        worksheet.write(10,0,"SAN - Turandot USD",format_header)
        worksheet.write(12,1,"Statistics",format_header)

        # funds_cmmdty = funds_cmmdty.loc[["BENIDUI Equity", "BELICUS Equity"]]
        
        for i,stat in enumerate(funds_cmmdty.columns.drop("VaR")):
            # -- Nabucco --
            worksheet.write(1,2+i,stat,format_title)
            if stat in ["Cumulative","Vol","Tracking Error","Max. Drawdown"]:
                worksheet.write(2,2+i,funds_cmmdty[stat].iloc[0],pct)
            else:
                worksheet.write(2,2+i,funds_cmmdty[stat].iloc[0],num)

            # -- Turandot --
            worksheet.write(11,2+i,stat,format_title)
            if stat in ["Cumulative","Vol","Tracking Error","Max. Drawdown"]:
                worksheet.write(12,2+i,funds_cmmdty[stat].iloc[-1],pct)
            else:
                worksheet.write(12,2+i,funds_cmmdty[stat].iloc[-1],num)
            

        # Ajustar ancho de columnas
        worksheet.set_column("A:A", )
        worksheet.set_column("B:B", 10)
        worksheet.set_column("C:C", 15)
        worksheet.set_column("D:N", 13)

    #Extraer los datos del buffer
    data = output.getvalue()
    return data

@st.cache_data
def formato_bbva(funds_cmmdty):
    """
    Crea un reporte Excel con el estilo de BBVA, incluyendo dos hojas: 
    'BBVA Risk Metricks' para visualización directa e 'inputs' para carga de datos.
    Incluye campos específicos para la duración de los fondos Strategic y Absolute.
    """
    output = io.BytesIO()
    
    options = {'nan_inf_to_errors': True}
    with pd.ExcelWriter(output, engine="xlsxwriter",engine_kwargs={'options': options}) as writer:
        workbook = writer.book

        # -- Hoja BBVA Risk Metricks --
        worksheet1 = workbook.add_worksheet("BBVA Risk Metricks")

        # -- Hoja de inputs --
        worksheet = workbook.add_worksheet("inputs")

        # --- TUS FORMATOS ---
        num = workbook.add_format({"num_format": "_-#,##0.00_-", "font_name":"Lato Light", 
                                            "align":"center", "valign":"vcenter"})

        pct = workbook.add_format({"num_format": '0.00%', "font_name":"Lato Light",
                                        "align":"center", "valign":"vcenter"})
        
        header = {"align":"left", "valign":"vcenter", "font_name":"Lato Light",
                                            "font_size":11,"bg_color":"#FFFFFF", "font_color":"#000000", "bold":True,
                                            }
        
        format_header = workbook.add_format(header)

        format_header_2 = workbook.add_format({"align":"left", "valign":"vcenter", "font_name":"Lato Light",
                                            "font_size":11, "font_color":"#000000", "bold":True, "bottom":1
                                            })
        
        format_header_3 = workbook.add_format({"align":"left", "valign":"vcenter", "font_name":"Lato Light",
                                            "font_size":11, "font_color":"#000000", "bold":True,
                                            })

        format_left = workbook.add_format({**header,'top': 1,'bottom': 1,'left': 1,'align': 'center','bold': True})

        format_right = workbook.add_format({**header,'top': 1,'bottom': 1,'right': 1,'align': 'center','bold': True})
      
        format_title = workbook.add_format({"align":"center", "valign":"vcenter", "font_name":"Lato Light",
                                            "font_size":11, "font_color":"#000000", "bg_color":"#DDEBF7",
                                            "bold":True,"text_wrap": True,"bottom": 5,"bottom_color": "#BFBFBF","bold":True})
        
        format_inferior = workbook.add_format({"bottom":1})

        format_superior = workbook.add_format({"top":1})

        format_trama = workbook.add_format({"pattern": 14})

        #                        --- DISEÑO ---

        #               -- Hoja BBVA Risk Metricks --

        worksheet1.write(1,1,"",format_inferior)
        worksheet1.write(0,2,"BBVA",format_header_3)
        worksheet1.write(0,4,"BBVA",format_header_3)
        worksheet1.write(1,2,"Absolute GT",format_header_2)
        worksheet1.write(1,4,"Strategic Eq",format_header_2)

        worksheet1.write(2,1,"Duration",format_header_3)

        for i,stat in enumerate(funds_cmmdty.columns.drop("VaR")):
            # -- Absolute --
            worksheet1.write(3+i,1,stat,format_header_3)
            if stat in ["Cumulative","Vol","Tracking Error","Max. Drawdown"]:
                worksheet1.write(3+i,2,funds_cmmdty[stat].iloc[-1],pct)
            else:
                worksheet1.write(3+i,2,funds_cmmdty[stat].iloc[-1],num)

            # -- Strategic --
            if stat in ["Cumulative","Vol","Tracking Error","Max. Drawdown"]:
                worksheet1.write(3+i,4,funds_cmmdty[stat].iloc[0],pct)
            else:
                worksheet1.write(3+i,4,funds_cmmdty[stat].iloc[0],num)

        worksheet1.write(2+len(funds_cmmdty.columns),1,"",format_superior)
        worksheet1.write(2+len(funds_cmmdty.columns),2,"",format_superior)
        worksheet1.write(2+len(funds_cmmdty.columns),4,"",format_superior)

        # Ajustar ancho de columnas
        worksheet1.set_column("A:A",3)
        worksheet1.set_column("B:B", 18)
        worksheet1.set_column("C:C",13)
        worksheet1.set_column("D:D",3)
        worksheet1.set_column("E:E",13)


        #                   -- Hoja de inputs --
        worksheet.hide_gridlines(2)

        for i in range(15):
             # -- linea de trama --
            worksheet.write(7,i,"",format_trama)

        worksheet.write(0,0,"BBVA - Absolute USD",format_header)
        worksheet.write(2,1,"Statistics",format_header)
        worksheet.write(10,0,"BBVA - Strategic USD",format_header)
        worksheet.write(12,1,"Statistics",format_header)

        worksheet.write(4,1,"Duration",format_left)
        worksheet.write(4,2,"",format_right)

        worksheet.write(14,1,"Duration",format_left)
        worksheet.write(14,2,"",format_right)

        for i,stat in enumerate(funds_cmmdty.columns.drop("VaR")):
            # -- Absolute --
            worksheet.write(1,2+i,stat,format_title)
            if stat in ["Cumulative","Vol","Tracking Error","Max. Drawdown"]:
                worksheet.write(2,2+i,funds_cmmdty[stat].iloc[-1],pct)
            else:
                worksheet.write(2,2+i,funds_cmmdty[stat].iloc[-1],num)

            # -- Strategic --
            worksheet.write(11,2+i,stat,format_title)
            if stat in ["Cumulative","Vol","Tracking Error","Max. Drawdown"]:
                worksheet.write(12,2+i,funds_cmmdty[stat].iloc[0],pct)
            else:
                worksheet.write(12,2+i,funds_cmmdty[stat].iloc[0],num)
            

        # Ajustar ancho de columnas
        worksheet.set_column("A:A", )
        worksheet.set_column("B:B", 10)
        worksheet.set_column("C:C", 15)
        worksheet.set_column("D:N", 13)

    #Extraer los datos del buffer
    data = output.getvalue()
    return data

@st.cache_data
def formato_morgan_stanley(funds_cmmdty):
    """
    Genera reportes individuales para los fondos de Morgan Stanley (Risk Control o Growth).
    Adapta el nombre de la hoja y los títulos dinámicamente según el ticker procesado.
    """
    output = io.BytesIO()

    options = {'nan_inf_to_errors': True}
    with pd.ExcelWriter(output, engine="xlsxwriter",engine_kwargs={'options': options}) as writer:
        workbook = writer.book

        titulo=None
        if funds_cmmdty.index == "MSHRCZU Equity":
            titulo = "MS Risk Control USD"
        else:
            titulo = "MS Growth USD"

        worksheet = workbook.add_worksheet(titulo[:-4])

        # --- TUS FORMATOS ---
        num = workbook.add_format({"num_format": "_-#,##0.00_-", "font_name":"Lato Light", 
                                            "align":"center", "valign":"vcenter"})

        pct = workbook.add_format({"num_format": '0.00%', "font_name":"Lato Light",
                                        "align":"center", "valign":"vcenter"})
        
        header = {"align":"left", "valign":"vcenter", "font_name":"Lato Light",
                                            "font_size":11,"bg_color":"#FFFFFF", "font_color":"#000000", "bold":True,}
        
        format_header = workbook.add_format(header)

        format_title = workbook.add_format({"align":"center", "valign":"vcenter", "font_name":"Lato Light",
                                            "font_size":11, "font_color":"#000000", "bg_color":"#DDEBF7",
                                            "bold":True,"text_wrap": True,"bottom": 5,"bottom_color": "#BFBFBF","bold":True})

            # --- DISEÑO ---
        
        worksheet.hide_gridlines(2)

        worksheet.write(0,0,titulo,format_header)
        worksheet.write(2,1,"Statistics",format_header)
        
        for i,stat in enumerate(funds_cmmdty.columns.drop("VaR")):
            
            worksheet.write(1,2+i,stat,format_title)
            if stat in ["Cumulative","Vol","Tracking Error","Max. Drawdown"]:
                worksheet.write(2,2+i,funds_cmmdty[stat].iloc[0],pct)
            else:
                worksheet.write(2,2+i,funds_cmmdty[stat].iloc[0],num)

            
        # Ajustar ancho de columnas
        worksheet.set_column("A:A", )
        worksheet.set_column("B:B", 10)
        worksheet.set_column("C:C", 15)
        worksheet.set_column("D:N", 13)

    #Extraer los datos del buffer
    data = output.getvalue()
    return data,titulo

@st.cache_data
def formato_rothschild(funds_cmmdty):
    """
    Construye un reporte bilingüe (Inglés/Español) con el formato detallado de Rothschild.
    Organiza las métricas en secciones de Retorno, Riesgo y Riesgo/Retorno, 
    e incluye resaltado en color (rojo/amarillo) para métricas críticas como Duration.
    """
    output = io.BytesIO()

    options = {'nan_inf_to_errors': True}
    with pd.ExcelWriter(output, engine="xlsxwriter", engine_kwargs={'options': options}) as writer:
        workbook = writer.book
        worksheet = workbook.add_worksheet("Rothschild Risk Stats")
        worksheet.hide_gridlines(2)

        # --- DEFINICIÓN DE FORMATOS ---
        base_font = {"font_name": "Lato Light", "font_size": 11}
        
        fmt_yellow_hdr = workbook.add_format({**base_font, "bg_color": "#FFFF00", "bold": True, "align": "left"})
        
        fmt_section = workbook.add_format({**base_font, "bold": True, "top": 1})

        fmt_section_2 = workbook.add_format({**base_font, "bold": True, "top": 2, "top_color": "#F4B084"})

        fmt_red_row = workbook.add_format({**base_font, "bg_color": "#FF0000", "bold": False})
        
        num = workbook.add_format({**base_font, "num_format": "_-#,##0.00_-", "align": "center"})
        pct = workbook.add_format({**base_font, "num_format": "0.00%", "align": "center"})
        pct_2 = workbook.add_format({**base_font, "num_format": "0.00%", "align": "center", "bottom":1})
        
        label = workbook.add_format({**base_font, "align": "left"})

        # --- ESCRITURA DE DATOS ---

        worksheet.write("B3", "USD", fmt_yellow_hdr)
        worksheet.write("E3", "USD Spanish", fmt_yellow_hdr)
        worksheet.write("C3", "", fmt_yellow_hdr)
        worksheet.write("F3", "", fmt_yellow_hdr)
        
        worksheet.write("B6", "Return", fmt_section_2)
        worksheet.write("E6", "Retorno", fmt_section_2)
        worksheet.write("C6", "", fmt_section_2)
        worksheet.write("F6", "", fmt_section_2)
        
        worksheet.write("B7", "Total Return", label)
        worksheet.write("E7", "Retorno total", label)

        worksheet.write("C7", funds_cmmdty.get("Cumulative", [0])[0], workbook.add_format({**base_font, "num_format": "0.00%", "align": "center","bottom":1}))
        worksheet.write("F7", funds_cmmdty.get("Cumulative", [0])[0], workbook.add_format({**base_font, "num_format": "0.00%", "align": "center","bottom":1}))

        worksheet.write("B8", "Risk", fmt_section)
        worksheet.write("E8", "Riesgo", fmt_section)
        
        worksheet.write("B9", "Standard Deviation (Annualized)", label)
        worksheet.write("E9", "Desviación Estándar (Anualizado)", label)
        worksheet.write("C9", funds_cmmdty.get("Vol", [0])[0], pct)
        worksheet.write("F9", funds_cmmdty.get("Vol", [0])[0], pct)
        
        worksheet.write("B10", "VaR 95% (Daily)", label)
        worksheet.write("E10", "VaR 95% (Diario ex-post)", label)
        worksheet.write("C10", funds_cmmdty.get("VaR", [0])[0], pct)
        worksheet.write("F10", funds_cmmdty.get("VaR", [0])[0], pct)
        
        worksheet.write("B11", "Tracking Error (Annualized)", label)
        worksheet.write("E11", "Tracking Error (Anualizado)", label)
        worksheet.write("C11", funds_cmmdty.get("Tracking Error", [0])[0], pct_2)
        worksheet.write("F11", funds_cmmdty.get("Tracking Error", [0])[0], pct_2)

        worksheet.write("B12", "Risk/Return", fmt_section)
        worksheet.write("E12", "Riesgo/Retorno", fmt_section)
        
        metrics = [
            ("Sharpe Ratio", "Ratio Sharpe", "num"),
            ("Information Ratio", "Information Ratio", "num"),
            ("Sortino Ratio", "Sortino Ratio", "num"),
            ("Treynor Measure", "Medida Treynor", "num"),
            ("Beta (ex-post)", "Beta (ex-post)", "num"),
            ("Correlation", "Correlación", "num"),
            ("R^2", "R^2", "num"),
        ]

        row = 12
        for eng, esp, fmt_type in metrics:
            worksheet.write(row, 1, eng, label)
            worksheet.write(row, 4, esp, label)
            
            row += 1

        #valores de Risk/Return
        worksheet.write("C13", funds_cmmdty.get("Sharpe Ratio", [0])[0], num)
        worksheet.write("F13", funds_cmmdty.get("Sharpe Ratio", [0])[0], num)
        worksheet.write("C14", funds_cmmdty.get("Info. Ratio", [0])[0], num)
        worksheet.write("F14", funds_cmmdty.get("Info. Ratio", [0])[0], num)
        worksheet.write("C15", funds_cmmdty.get("Sortino Ratio", [0])[0], num)
        worksheet.write("F15", funds_cmmdty.get("Sortino Ratio", [0])[0], num)
        worksheet.write("C16", funds_cmmdty.get("Treynor Ratio", [0])[0], num)
        worksheet.write("F16", funds_cmmdty.get("Treynor Ratio", [0])[0], num)
        worksheet.write("C17", funds_cmmdty.get("Beta", [0])[0], num)
        worksheet.write("F17", funds_cmmdty.get("Beta", [0])[0], num)
        worksheet.write("C18", funds_cmmdty.get("Correlation", [0])[0], num)
        worksheet.write("F18", funds_cmmdty.get("Correlation", [0])[0], num)
        worksheet.write("C19", funds_cmmdty.get("R^2", [0])[0], num)
        worksheet.write("F19", funds_cmmdty.get("R^2", [0])[0], num)

        #Fila Especial: DURATION (Fila 19 - Resaltada en Rojo)
        worksheet.write(19, 1, "Duration", fmt_red_row)
        worksheet.write(19, 2, "", fmt_red_row)
        worksheet.write(19, 4, "Duration", fmt_red_row)
        worksheet.write(19, 5, "", fmt_red_row)

        # MAX DRAWDOWN y Cierre (Fila 20)
        worksheet.write(20, 1, "Max Drawdown", label)
        worksheet.write(20, 4, "Caída Maxima", label)
        worksheet.write("C21", funds_cmmdty.get("Max. Drawdown", [0])[0], pct)
        worksheet.write("F21", funds_cmmdty.get("Max. Drawdown", [0])[0], pct)
        
        # Línea final inferior
        worksheet.write(21, 1, "", workbook.add_format({"top": 1}))
        worksheet.write(21, 2, "", workbook.add_format({"top": 1}))
        worksheet.write(21, 4, "", workbook.add_format({"top": 1}))
        worksheet.write(21, 5, "", workbook.add_format({"top": 1}))

        # --- CONFIGURACIÓN DE COLUMNAS ---
        worksheet.set_column("A:A", 2)
        worksheet.set_column("B:B", 35)
        worksheet.set_column("C:C", 10)
        worksheet.set_column("D:D", 5)
        worksheet.set_column("E:E", 35)
        worksheet.set_column("F:F", 10)

    data = output.getvalue()
    return data

def generar_excel_fondos(assets,fnds_cmmdty,fecha_fin,periodo):
    """
    Orquestador que identifica qué entidades financieras están presentes en la 
    selección de activos y dispara la generación de sus reportes específicos.

    Parámetros:
    assets (list): Tickers seleccionados por el usuario.
    fnds_cmmdty (DataFrame): Tabla de estadísticas (KPIs) calculadas.
    fecha_fin (datetime): Fecha final del reporte para el nombre del archivo.
    periodo (str): Periodo analizado (ej. YTD, MTD).
    """
    if assets is None:
        assets = []

    # Mapeo de entidades a sus funciones de diseño
    config_fondos = {
        "Santander": {
            "tickers": ["BENIDUI Equity", "BELICUS Equity"],
            "diseno": formato_santander,
            "tipo": "agrupado"
        },
        "BBVA": {
            "tickers": ["BBSALIU Equity", "BBAGTIU Equity"],
            "diseno": formato_bbva,
            "tipo": "agrupado"
        },
        "Morgan Stanley": {
            "tickers": ["MSHRCZU Equity", "MSHZUSD Equity"],
            "diseno": formato_morgan_stanley,
            "tipo": "individual"
        },
        "Rothschild": {
            "tickers": ["RWMWICU Equity"],
            "diseno": formato_rothschild,
            "tipo": "agrupado"
        }
    }

    for entidad, info in config_fondos.items():
        activos_presentes = list(set(info["tickers"]).intersection(set(assets)))
        # st.write(activos_presentes)
        if activos_presentes:
            if info["tipo"] == "agrupado":
                # Generamos el excel pasando la función de diseño correspondiente
                excel_data = info["diseno"](fnds_cmmdty.loc[info["tickers"]])

                crear_boton(entidad, excel_data,fecha_fin,periodo)
                pass
            else:
                for ticker in activos_presentes:
                    excel_data, titulo = info["diseno"](fnds_cmmdty.loc[[ticker]])
                    crear_boton(titulo, excel_data,fecha_fin,periodo)
                    pass

def crear_boton(nombre, data,fecha_fin=None,periodo=None):
    """
    Genera un componente st.download_button estandarizado en la interfaz de Streamlit.

    Centraliza la lógica de nombrado de archivos y asignación de tipos MIME 
    para asegurar que las descargas de Excel (.xlsx) funcionen correctamente.

    Parámetros:
    nombre (str): Nombre del banco o fondo para la etiqueta del botón.
    data (bytes): Contenido del archivo Excel en memoria (buffer).
    """
    st.download_button(
        label=f"Download Report {nombre}",
        data=data,
        file_name=f"{nombre} {fecha_fin} {periodo}.xlsx" if fecha_fin else f"{nombre} {periodo}.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        key=f"btn_{nombre}"
    )

# -- Funciones para el proceso de Benchmarks --
st.cache_data
def start_date_fun(end_date, n_months=1, YTD=False):
    # Get n_months for YTD
    if YTD:
        n_months = end_date.month
    
    # Create date
    _date = dt.date(end_date.year, end_date.month, 28)
    # Substract days to change month
    new_date = _date - dt.timedelta(days=31*n_months)
    # Create new date
    start_date = dt.date(new_date.year, 
                         new_date.month, 
                         cd.monthrange(new_date.year, new_date.month)[-1])
    return pd.to_datetime(start_date)

st.cache_data
def returns_table_bmrk(df_returns, end_date, start_date_SI, name):
    # Get start dates for returns
    end_date = pd.to_datetime(end_date)
    start_date_SI = pd.to_datetime(start_date_SI)

    start_1M = start_date_fun(end_date, n_months=1)
    start_3M = start_date_fun(end_date, n_months=3)
    start_6M = start_date_fun(end_date, n_months=6)
    start_12M = start_date_fun(end_date, n_months=12)
    start_YTD = start_date_fun(end_date, YTD=True)

    # List of start dates
    start_list = [start_1M, start_3M, start_6M, start_12M, start_YTD]
    
    # Calculate cum return
    return_1M = (1+df_returns.loc[(df_returns.index > start_1M) & (df_returns.index <= end_date)]).prod() - 1
    return_3M = (1+df_returns.loc[(df_returns.index > start_3M) & (df_returns.index <= end_date)]).prod() - 1
    return_6M = (1+df_returns.loc[(df_returns.index > start_6M) & (df_returns.index <= end_date)]).prod() - 1
    return_12M = (1+df_returns.loc[(df_returns.index > start_12M) & (df_returns.index <= end_date)]).prod() - 1
    return_YTD = (1+df_returns.loc[(df_returns.index > start_YTD) & (df_returns.index <= end_date)]).prod() - 1
    return_SI = (1+df_returns.loc[:end_date]).prod() - 1

    # Format results
    results = [return_1M, return_3M, return_6M, return_12M, return_YTD, return_SI]
    results = [f"{x*100:,.4f}" for x in results]
    df_results =  pd.DataFrame(data=[results],
                               columns=["1M", "3M", "6M", "12M", "YTD", "SI"],
                               index=[name])

    # Return start dates and dataframe
    return dict({"start_dates": start_list,
                 "results": df_results})

st.cache_data
def create_excel_bmrk(dict_results, end_date, df_bmk_info):
    """
    Function to write excel with benchmark returns
    * dict_results: dict with returns of benchmarks
    * end_date: date with date to calculate
    * df_bmk_info: Dataframe with benchmarks info
    """

    output = io.BytesIO()
    options = {'nan_inf_to_errors': True}
    with pd.ExcelWriter(output, engine="xlsxwriter", engine_kwargs={'options': options}) as writer:
        workbook = writer.book
    
        # Create sheet
        worksheet = workbook.add_worksheet("Benchmarks")

        # Formats
        format_returns = workbook.add_format({"num_format": '0.0000', "font_name":"Lato Light",
                                            "align":"right", "valign":"vcenter",
                                            "font_size":10, "font_color":"#1F4E78"
                                            })
        format_dates = workbook.add_format({"num_format": 'dd/mm/yyyy', "font_name":"Calibri",
                                            "font_size":11,
                                            "align":"center", "valign":"vcenter",
                                            "italic":True, "font_color":"#BFBFBF"
                                        })
        format_current_date = workbook.add_format({"num_format": 'mmm-yy', "font_name":"Calibri",
                                                "font_size":11, "bold":True,
                                                "align":"center", "valign":"vcenter"
                                                })
        format_headers = workbook.add_format({"font_name":"Calibri", "font_size":11,
                                            "bold":True, "top":1,
                                            "align":"center", "valign":"vcenter"
                                            })
        format_title =  workbook.add_format({"font_name":"Calibri", "font_size":11,
                                            "bold":True, "top":1,
                                            "align":"left", "valign":"vcenter"
                                            })
        format_subtitle =  workbook.add_format({"font_name":"Lato Light", "font_size":10,
                                                "align":"left", "valign":"vcenter"
                                            })
        format_note = workbook.add_format({"font_name":"Lato Light", "font_size":10,
                                        "align":"left", "valign":"vcenter", 
                                        "italic":True, "text_wrap":True
                                        })

        # Set columns width
        worksheet.set_column(0,0, width=24.29)
        worksheet.set_column(1,6, width=10.86)
        
        # Set start row to write
        start_row = 3
        # Iterate benchmarks and write data
        for i in df_bmk_info.index:
            # Get values to write
            title = df_bmk_info.loc[i]["Title"]
            subtitle = df_bmk_info.loc[i]["Subtitle"]
            note = df_bmk_info.loc[i]["Comment"]
            benchmark = df_bmk_info.loc[i]["Benchmark"]
            start_dates = dict_results[benchmark]["start_dates"]
            returns = dict_results[benchmark]["results"]

            # Append start date
            start_dates.append(df_bmk_info.loc[i]["Start"])
            
            # Write current date
            worksheet.write(start_row, 0, end_date, format_current_date)
            # Write dates
            worksheet.write_row(start_row, 1, start_dates, format_dates)
            # Write headers
            worksheet.write_row(start_row+1, 1, returns.columns, format_headers)
            # Write title
            worksheet.write_string(start_row+1, 0, title, format_title)
            # Write Subtitle
            worksheet.write_string(start_row+2, 0, subtitle, format_subtitle)
            # Write returns
            worksheet.write_row(start_row+2, 1, returns.values.flatten(), format_returns)
            # Merge and write comment
            if pd.isna(note):
                start_row += 5
                continue
            worksheet.merge_range(start_row+4,0, start_row+5,6, note, format_note)

            start_row += 8
            
        # # Close workbook
        # workbook.close()

    #Extraer los datos del buffer
    data = output.getvalue()
    return data

st.cache_data
def date_bmrk_process(_data):

    # Get min and max price date
    df_prices = _data["Prices"].set_index('Date')
    # df_prices = df_prices.dropna()
    max_date = pd.to_datetime(df_prices.index.max())
    min_date = pd.to_datetime(df_prices.index.min())

    # If max date is last month day do nothing
    if max_date.day == max_date.daysinmonth:
        pass
    # If max date is friday go till sunday, but
    elif max_date.weekday() == 4:
        max_date = max_date + pd.Timedelta(days=2)
        # If new max date is next month go back 1 day
        if max_date.day == 1:
            max_date = max_date - pd.Timedelta(days=1)

    return max_date, min_date


#Funciones para generar el proceso de monthly returns tables

def funds_port_cumm_rend(_data, fecha_fin, ticker_map, periodicity="Custom Date", c_d=None):

    df_info = _data['Info']
    index_cols = df_info[df_info['Type'].isin(['Fund', 'Commodity'])]['Ticker'].tolist()

    df_prices = _data['Prices'].set_index('Date')
    df_ocw = _data['OCWHAUA LX Equity'].set_index('Date')
    df_dfaf = _data["FDAF"].set_index("Date")

    df_prices = df_prices.join(df_ocw, how='left')
    df_prices = df_prices.join(df_dfaf, how="left")

    df_prices_all = df_prices[index_cols]

    #ffill para ocw y dfaf
    df_prices_all['OCWHAUA LX Equity'] = df_prices_all['OCWHAUA LX Equity'].ffill()
    df_prices_all['FDAF'] = df_prices_all['FDAF'].ffill()

    # Definición de Fecha de Inicio según Periodicidad
    fecha_inicio_aux,fecha_inicio_analisis = start_dt(fecha_fin, periodicity,c_d)

    if fecha_inicio_aux == "INSUFFICIENT_DATA":
        st.warning(f"Insufficient historical data for {periodicity}. "
                f"Records start on: {pd.to_datetime('2015-12-03').date()}")
        st.stop()
    else:
        # Lógica de asignación final
        if periodicity == 'Since Inception':

            fecha_inicio = df_prices.index.min()
            fecha_inicio_analisis = fecha_inicio

        else:

            idx_start = df_prices.index.get_indexer([fecha_inicio_aux], method='backfill')[0]
            fecha_inicio = df_prices.index[idx_start]
            # fecha_inicio_precios = df_prices.index[idx_start_proces]

        
        st.success(f"Analysis period: {fecha_inicio_analisis.strftime('%Y-%m')} to {pd.to_datetime(fecha_fin).strftime('%Y-%m')}")

    #precios para el cálculo de los retornos
    prices_to_returns = df_prices_all.loc[:fecha_fin]
    returns_2,fechas_reales = kit_metricas.df_returns(prices_to_returns)


    returns = returns_2.loc[fecha_inicio: fecha_fin]
    #Para el caso de ocw y dfaf solo se quedan con los valareos donde las fechs coincidan 
    returns['OCWHAUA LX Equity'] = returns['OCWHAUA LX Equity'].where(df_ocw["OCWHAUA LX Equity"].notna())
    returns['FDAF'] = returns['FDAF'].where(df_dfaf["FDAF"].notna())
    returns_nan = returns.copy()
    returns_z=returns.fillna(0)

    # _____________ Portafolios _______________

    df_fixed_portfolios = _data['Portfolio Prices'].set_index('Date')
    df_nominals = _data['Nominals'].copy()
    df_prices_all_port=portfolio_Prices(df_prices,df_fixed_portfolios,df_nominals)

    prices_to_returns_port = df_prices_all_port.loc[:fecha_fin]

    returns_port,fechas_reales_port = kit_metricas.df_returns(prices_to_returns_port)
    returns_port = returns_port.loc[fecha_inicio:fecha_fin]

    #returns con NaN para el cálculo de las métricas
    returns_port_nan = returns_port.copy()
    returns_port=returns_port.replace(0,np.nan)
    returns_z_port=returns_port.fillna(0)

    total_full_returns = pd.concat([returns_z_port, returns_z],axis=1)
    #aplicación de mask nan para recuperar los NaN originales y no confundirlos con rendimientos originales
    total_full_returns_nan = pd.concat([returns_port_nan, returns_nan], axis=1)
    mask_nan = total_full_returns_nan.isna()
    total_real_returns = total_full_returns.mask(mask_nan)
     
    # ____________ Retornos Acumulados de los fondos y portafolios ____________

    grupos_mensuales = total_real_returns.groupby(pd.Grouper(freq='M'))

    #Aplicar la función a cada mes y guardar el último valor (el total acumulado del mes)
    resultados_meses = []

    for fecha_fin_mes, sub_df in grupos_mensuales:
        if not sub_df.empty:
            # Formateamos la fecha a Año-Mes (ej. "2026-06")
            mes_formateado = fecha_fin_mes.strftime("%b'%y")
            
            # Se obtiene el rendimiento acumulado del mes y se agrega a los resultados de los meses
            df_mes_acumulado = kit_metricas.cumm_return(sub_df, fecha_fin=mes_formateado)
            resultados_meses.append(df_mes_acumulado)

    # Concatenar todos los meses en un único DataFrame final
    df_cumm_full = (pd.concat(resultados_meses)).T

    map_names = {v: k for k, v in ticker_map.items()}
    final_df = df_cumm_full.rename(index=map_names)


    return final_df


# ---------- Funciones para el proceso de PCE Benchmarks ----------

@st.cache_data
def pce_start_date(end_dt, period, inception_date=None):
    """
    Devuelve la fecha de inicio correspondiente a un periodo dado
    basado en una fecha de referencia (end_dt).
    """
    # Aseguramos que la fecha de referencia sea un Timestamp de Pandas al fin de ese mes
    end_dt = pd.to_datetime(end_dt, format="%B-%y") if isinstance(end_dt, str) else pd.to_datetime(end_dt)
    end_dt = end_dt + pd.offsets.MonthEnd(0)
    
    if period == "MTD":
        return (end_dt.replace(day=1) - pd.Timedelta(days=1))
        
    elif period == "YTD":
        return pd.Timestamp(year=end_dt.year - 1, month=12, day=31)
        
    elif period == "3M":
        fecha_hace_3m = end_dt - pd.DateOffset(months=3)
        return fecha_hace_3m + pd.offsets.MonthEnd(0)
        
    elif period == "6M":
        fecha_hace_6m = end_dt - pd.DateOffset(months=6)
        return fecha_hace_6m + pd.offsets.MonthEnd(0)
        
    elif period in ["12M", "1Y"]:
        fecha_hace_12m = end_dt - pd.DateOffset(months=12)
        return fecha_hace_12m + pd.offsets.MonthEnd(0)
        
    elif period in ["SI", "Since Inception"]:
        if inception_date is None:
            raise ValueError("Para el periodo 'Since Inception' debes proveer una 'inception_date'.")
        
        # OJO: Retornamos la fecha de inicio de operaciones EXACTA (sin MonthEnd)
        # Intentamos parsearla de manera flexible (día/mes/año o mes/año)
        return pd.to_datetime(inception_date, dayfirst=True)

    elif period == "Since New Strategy Inception":
        if inception_date is None:
            raise ValueError("Para el periodo 'Since Inception New Strategy' debes proveer una 'inception_date'.")
                
        return pd.to_datetime(inception_date, dayfirst=True)

    elif period == "Since FA became IM":
                    
        return pd.to_datetime(inception_date, dayfirst=True)

    else:
        raise ValueError(f"Periodo '{period}' no reconocido.")
    
@st.cache_data(show_spinner=False)
def pce_values(df_matrix):
    dict_funds = {}
    unique_entities = df_matrix["Entity"].unique()
    for entt in unique_entities:
        df_sub = df_matrix[df_matrix["Entity"]==entt]

        df_pivot = df_sub.pivot_table(
                        index="Start Date",
                        columns="Fund",
                        values="PCE",
                        aggfunc="sum"
                        )
        
        pivot_columns = df_pivot.columns

        for col in pivot_columns:

            dict_funds[f"{entt}_{col}"] = df_pivot[col].dropna()

    return dict_funds

@st.cache_data
def segmentar_periodo_por_spreads(start_dt, end_dt, fund_spreads):
    """
    Divide un rango [start_dt, end_dt] en sub-intervalos (tramos) de acuerdo
    a las fechas en las que cambia el spread del fondo.
    """
    fechas_spread = sorted([pd.to_datetime(f, dayfirst=True) for f in fund_spreads.keys()])
    if not fechas_spread:
        return []
        
    tramos = []
    intervalos_vigencia = []
    for i in range(len(fechas_spread)):
        inicio_vigencia = fechas_spread[i]
        fin_vigencia = fechas_spread[i+1] if i + 1 < len(fechas_spread) else pd.Timestamp.max
        spread_val = fund_spreads[fechas_spread[i]]
        intervalos_vigencia.append((inicio_vigencia, fin_vigencia, spread_val))
        
    for inicio_vig, fin_vig, spread_val in intervalos_vigencia:
        inter_start = max(start_dt, inicio_vig)
        inter_end = min(end_dt, fin_vig)
        
        if inter_start < inter_end:
            tramos.append({
                "start": inter_start,
                "end": inter_end,
                "spread_anual": spread_val
            })
            
    return tramos

@st.cache_data(show_spinner=False)
def excel_pce_format(df_prices, resultados_fondo, entidad, fondos_list, spreads_clean, end_date):
    """
    Función de diseño generalizada para exportar a un buffer en memoria
    los cálculos del PCE y Spread con el formato institucional clásico (estilo BBVA).
    """
    output = io.BytesIO()
    
    # Configuramos el escritor de Pandas con XlsxWriter
    options = {'nan_inf_to_errors': True}
    with pd.ExcelWriter(output, engine="xlsxwriter", engine_kwargs={'options': options}) as writer:
        workbook = writer.book
        
        # --- DEFINICIÓN DE FORMATOS (Tipografía Lato y Estilos) ---
        base_fmt = {"align": "left", "valign": "vcenter", "font_name": "Calibri"}
        base_right = {**base_fmt, "align": "right"}
        base_center = {**base_fmt, "align": "center"}
   
        # Cabeceras principales de tablas (Alineación Centrada)
        titulos_bg_blue = workbook.add_format({**base_center, "font_size": 11, "bg_color": "#0070C0", "font_color": "#FFFFFF", "bold": True})
        titulos_bg_green = workbook.add_format({**base_center, "font_size": 11, "bg_color": "#00B050", "font_color": "#FFFFFF", "bold": True})
        titulos_bg_vf = workbook.add_format({**base_center,"font_size":11,"bg_color":"#005426", "font_color":"#FFFFFF", "bold":True,})
        values_a1 = workbook.add_format({**base_fmt,"font_size":11,"bg_color":"#FFFFFF", "font_color":"#0070C0", "bold":True,})
        values_a2 = workbook.add_format({**base_fmt,"font_size":11,"bg_color":"#FFFFFF", "font_color":"#0070C0", "bold":False,})
        values_v = workbook.add_format({**base_fmt,"font_size":11,"bg_color":"#FFFFFF", "font_color":"#005426", "bold":True,})
    

        # Formatos para datos (Números, Fechas y Porcentajes)
        fmt_date_blue = workbook.add_format({**base_center, "font_size": 11,"bg_color":"#FFFFFF", "font_color":"#0070C0", "bold":False, "num_format": "dd/mm/yyyy"})
        fmt_date = workbook.add_format({**base_center, "font_size": 11, "num_format": "mm/dd/yyyy","bold":False})
        fmt_date2 = workbook.add_format({**base_right, "font_size": 11, "num_format": "[$-es-ES]mmmm-yy","bold":False})
        fmt_decimal = workbook.add_format({**base_right, "font_size": 11, "num_format": "0.00","bold":False})
        fmt_decimal_blue = workbook.add_format({**base_right, "font_size": 11, "num_format": "0","bg_color": "#0070C0", "font_color": "#FFFFFF", "bold": True})
        fmt_pct_blue = workbook.add_format({**base_right, "font_size": 11, "num_format": "0.00%",'align': 'right', "bg_color": "#0070C0", "font_color": "#FFFFFF", "bold": True})
        fmt_pct_blue2 = workbook.add_format({**base_right, "font_size": 11, "num_format": "0.00000%", 'align': 'right', "bg_color": "#0070C0", "font_color": "#FFFFFF", "bold": True})
        fmt_pct_blue3 = workbook.add_format({**base_right, "font_size": 11, "num_format": "0.00%",'align': 'center', "bg_color": "#0070C0", "font_color": "#FFFFFF", "bold": True})
        
        fmt_dias_v = workbook.add_format({**base_right, "font_size": 11, "num_format": "0",'align': 'center',"bg_color": "#00B050", "font_color": "#FFFFFF", "bold": True})
        fmt_pce_v = workbook.add_format({**base_right, "font_size": 11, "num_format": "0.00%","bg_color": "#00B050", "font_color": "#FFFFFF", "bold": True})
        fmt_total_vf = workbook.add_format({**base_right, "font_size": 11, "num_format": "0.00%","bg_color": "#005426", "font_color": "#FFFFFF", "bold": True})

        fmt_date_dec = workbook.add_format({**base_center, "font_size": 11, "num_format": "mm/dd/yyyy", "bold": False, "bottom": 1})
        fmt_date2_dec = workbook.add_format({**base_right, "font_size": 11, "num_format": "[$-es-ES]mmmm-yy", "bold": False, "bottom": 1})
        fmt_decimal_dec = workbook.add_format({**base_right, "font_size": 11, "num_format": "0.00", "bold": False, "bottom": 1})

        
        # Formato para datos generales de los tramos (con borde inferior muy tenue/gris)
        fmt_data_border = workbook.add_format({"font_name": "Calibri",'num_format': '0.00%','align': 'center','valign': 'vcenter','bottom': 1,'bottom_color': '#D3D3D3'})
        fmt_spread_border = workbook.add_format({"font_name": "Calibri",'num_format': '0.00%','align': 'right','valign': 'vcenter','bottom': 1,'bottom_color': '#D3D3D3'})
        fmt_data_border_core = workbook.add_format({"font_name": "Calibri",'num_format': '0.00%','align': 'right','valign': 'vcenter','bottom': 1,'bottom_color': '#D3D3D3',
                                                    "right": 2,"right_color": "#000000"})
        
        # Formato de fechas para los tramos
        fmt_date_border = workbook.add_format({"font_name": "Calibri",'num_format': 'mm/dd/yyyy','align': 'center','valign': 'vcenter','bottom': 1,'bottom_color': '#D3D3D3',"font_color": "#0070C0",'bold': True})
        fmt_date_border2 = workbook.add_format({"font_name": "Calibri",'num_format': 'mm/dd/yyyy','align': 'center','valign': 'vcenter','bottom': 2,'bottom_color': '#000000', "font_color": "#0070C0",'bold': True})

        # Formato para números enteros (Días)
        fmt_int_border = workbook.add_format({"font_name": "Calibri",'num_format': '#,##0','align': 'center','valign': 'vcenter','bottom': 1,'bottom_color': '#D3D3D3'})

        # Formato para los textos descriptivos de la primera columna
        fmt_lbl_border = workbook.add_format({"font_name": "Calibri",'align': 'left','valign': 'vcenter','bottom': 1,'bottom_color': '#D3D3D3'})
        fmt_lbl_border2 = workbook.add_format({"font_name": "Calibri",'align': 'left','valign': 'vcenter','bottom': 2,'bottom_color': '#000000',"font_color": "#000000",'bold': True})

        fmt_start_table = workbook.add_format({"font_name": "Calibri",'align': 'left','valign': 'vcenter','bold': True,'bottom': 2,'bottom_color': '#000000'})

        # --- FORMATOS CON BACKGROUND COLOR PARA TOTALES ---
        # Formato de etiqueta "Total" (Azul para mantener armonía o blanco limpio)
        fmt_total_lbl_clean = workbook.add_format({"font_name": "Calibri",'align': 'left','valign': 'vcenter','bold': True,'top': 1,'bottom': 2,'bottom_color': '#000000'})

        # Formato para el Total de Rtdad PCE (Fondo Azul con letras blancas/negras)
        # Usamos color azul brillante (#00A4E4) y letra negrita
        fmt_total_pce_bg = workbook.add_format({"font_name": "Calibri",'num_format': '0.00%','align': 'center','valign': 'vcenter','bold': True,'bg_color': '#0070C0','font_color': '#FFFFFF','top': 1,'bottom': 2,'bottom_color': '#000000'})

        # Formato para el Total de Días (Fondo Verde con letras blancas/negras)
        # Usamos el verde estándar de tu cabecera (#00B050)
        fmt_total_dias_bg = workbook.add_format({"font_name": "Calibri",'num_format': '#,##0','align': 'center','valign': 'vcenter','bold': True,'bg_color': '#00B050','font_color': '#FFFFFF','top': 1,'bottom': 2,'bottom_color': '#000000'})

        # Formato para las columnas de spread vacías en la fila de totales (sin fondo)
        fmt_total_spread_empty = workbook.add_format({"font_name": "Calibri", 'num_format': '0.00%','align': 'right','valign': 'vcenter','top': 1,'bottom': 2,'bottom_color': '#000000','bg_color': '#00B050','font_color': '#FFFFFF','bold': True})

        fmt_total_pce_spread_bg = workbook.add_format({"font_name": "Calibri",'num_format': '0.00%','align': 'right','valign': 'vcenter','bold': True,'bg_color': '#005426','font_color': '#FFFFFF','top': 1,'bottom': 2,'bottom_color': '#000000',
                                                       "right": 2,"right_color": "#000000"})


        for f_name in fondos_list:
            # Determinamos dinámicamente el nombre de la hoja
            col_key = f"{entidad}_{f_name}" if f_name in ["A", "B"] else f_name
            
            nombre_pestaña = f_name  # Valor por defecto si no entra en las condiciones
            
            if f_name in ["A", "B", "Tur & Nab"] and col_key in spreads_clean:
                datos_columna = spreads_clean[col_key]
                
                # 1. Si es un diccionario de Python estándar
                if isinstance(datos_columna, dict):
                    if datos_columna:  # Evitamos diccionarios vacíos
                        ultimo_spread = list(datos_columna.values())[-1]
                        nombre_pestaña = f"{int(ultimo_spread * 100)}%"
                        
                # 2. Si es una Serie de Pandas (de donde proviene el error de numpy)
                elif hasattr(datos_columna, "values") and not isinstance(datos_columna, dict):
                    # Accedemos de forma segura sin los paréntesis ()
                    valores_array = datos_columna.values
                    if len(valores_array) > 0:
                        ultimo_spread = valores_array[-1]
                        # Validamos que el spread sea numérico antes de formatearlo
                        try:
                            nombre_pestaña = f"{int(float(ultimo_spread) * 100)}%"
                        except (ValueError, TypeError):
                            nombre_pestaña = f_name
                            
                # 3. Si es una lista convencional
                elif isinstance(datos_columna, list) and len(datos_columna) > 0:
                    ultimo_spread = datos_columna[-1]
                    try:
                        nombre_pestaña = f"{int(float(ultimo_spread) * 100)}%"
                    except (ValueError, TypeError):
                        nombre_pestaña = f_name


                
            sheet_title = f"Cálculos PCE y Spread {nombre_pestaña}"
            worksheet = workbook.add_worksheet(sheet_title)
            

            #referencia para saber sobre los tramos de cada fondo
            df_preview_tramos = pd.DataFrame(resultados_fondo[f"{entidad}_{f_name}"]["SI"]["Tramos"])
            list_spread_anual = df_preview_tramos["Spread Anual"]
            
            # Habilitamos visualización de cuadrícula
            worksheet.hide_gridlines(2)
            
            # --- 1. CABECERA DE LA HOJA (Metadatos del PCE) ---
            
            worksheet.write("A1", "Año Análisis", titulos_bg_blue)
            worksheet.write("B1", end_date.year, titulos_bg_blue)
            worksheet.write("A2", "Fecha Inicio", values_a2)
            worksheet.write("B2", pd.Timestamp(year=end_date.year-1,month=12,day=31), fmt_date_blue)
            worksheet.write("A3", "Fecha Fin", values_a2)
            worksheet.write("B3", pd.Timestamp(year=end_date.year,month=12,day=31), fmt_date_blue)

            worksheet.write("B5", "Datos cálculo Spread", values_a1)
            worksheet.write("B6", "Spread constante", titulos_bg_blue)
            worksheet.write("B7", "Base", titulos_bg_blue)
            worksheet.write("B8", "Spread diario", titulos_bg_blue)

            #falta poner los datos corrrespondientes a la base, spread, etc
            for i in range(3+len(list_spread_anual)):
                if i >2:
                    worksheet.write(5,2+i,list_spread_anual[i-3],fmt_pct_blue)
                    worksheet.write(6,2+i,"365",fmt_decimal_blue)
                    worksheet.write(7,2+i,(1+list_spread_anual[i-3])**(1/365)-1,fmt_pct_blue2)

                else:
                    worksheet.write(5,2+i,"",titulos_bg_blue)
                    worksheet.write(6,2+i,"",titulos_bg_blue)
                    worksheet.write(7,2+i,"",titulos_bg_blue)


            worksheet.write("B10", "Series del PCE", titulos_bg_blue)
            worksheet.write("B11", "Source: Values StatPro Data Hub", values_a2)
            worksheet.write("B12", "Series: S-TI-NAM-USD-PR-OT-CORE-PCE", values_a2)
            worksheet.write("B13", "Values in USD", values_a2)
            

            start_row = 14

            # --------- 2. TABLA DINÁMICA DE PRECIOS DEL PCE (Histórico) ---------
            headers_tabla = ["Fecha para Informe", "Date", "Value", "Rtdad  PCE"]
            for col_num, header in enumerate(headers_tabla):
                worksheet.write(start_row-1, col_num, header, titulos_bg_blue)

            #depende de cuanto se combina de celdas dependiendo el número de spreads
            n_repetir = len(df_preview_tramos) if len(df_preview_tramos) > 1 else 1
            headers_tabla_2 = ["Número de Días"] + ["Spread"] * n_repetir + ["PCE+ Spread"]
            for col_num, header in enumerate(headers_tabla_2):
                if header == "PCE+ Spread":
                    worksheet.write(start_row-1, col_num+4, header, titulos_bg_vf)
                else:
                    worksheet.write(start_row-1, col_num+4, header, titulos_bg_green)

            # merge de las celda combinadas
            worksheet.merge_range(start_row-2, len(headers_tabla),
                                  start_row-2,len(headers_tabla)-1 + len(headers_tabla_2)-1,
                                  "Cálculo Spread",titulos_bg_green)

            worksheet.write(start_row-2,len(headers_tabla)-1 + len(headers_tabla_2),
                            "Core PCE+Spread",titulos_bg_vf)
            
            df_prices["Date"] = pd.to_datetime(df_prices["Date"])

            # a. Calculamos el límite máximo permitido para la columna "Date" (1 mes antes de end_date)
            # Si end_date es Mayo, el límite para "Date" será Abril.
            limite_fecha_b = end_date - pd.offsets.MonthEnd(1)

            # b. Filtramos el DataFrame para quedarnos solo con los registros permitidos
            df_filtrado = df_prices[df_prices["Date"] <= limite_fecha_b].reset_index(drop=True)
            
            # c. Escribir los registros históricos fila por fila
            for r_idx, row in df_filtrado.iterrows():
                row_num = start_row + r_idx
                
                # Obtenemos la fecha de la columna B como objeto Timestamp
                fecha_b = row["Date"]
                
                # CALCULAMOS EL MES PREVIO DIRECTAMENTE EN PYTHON:
                # 1. Le restamos 1 mes con DateOffset
                # 2. Nos aseguramos de obtener el último día de ese mes previo (equivalente a EOMONTH con desfasamiento)
                fecha_col_a = fecha_b + pd.offsets.MonthEnd(1)
                
                # Condición de diciembre (Noviembre en columna B + 1 mes de desfase = Diciembre)
                es_diciembre_pce = (fecha_b.month == 11)
                
                # Asignamos formatos
                f_date2 = fmt_date2_dec if es_diciembre_pce else fmt_date2
                f_date = fmt_date_dec if es_diciembre_pce else fmt_date
                f_decimal = fmt_decimal_dec if es_diciembre_pce else fmt_decimal
                
                # Escribimos en Excel usando .write_datetime() o .write() pasando el datetime nativo
                worksheet.write(row_num, 0, fecha_col_a.to_pydatetime(), f_date2)
                worksheet.write(row_num, 1, fecha_b.to_pydatetime(), f_date)
                
                valor_pce = row.get("PCE CORE Index", row.get("Value"))
                worksheet.write(row_num, 2, valor_pce, f_decimal)
                
            # El final de los datos históricos es dinámico
            last_pce_row = start_row + len(df_filtrado) - 1

            #se insertan los datos del MTD a la altura del último precio
            spread_diario = (1+list_spread_anual.iloc[-1])**(1/365)-1
            rtd_MTD_pce = (df_filtrado["PCE CORE Index"].iloc[-1]/df_filtrado["PCE CORE Index"].iloc[-2] - 1)
            next_month = df_filtrado["Date"].iloc[-1]  + pd.offsets.MonthEnd(1)
            dias_MTD_pce = (next_month - df_filtrado["Date"].iloc[-1]).days
            spread_MTD_pce = ((1+spread_diario)**(dias_MTD_pce)) - 1
            core_sum_MTD = rtd_MTD_pce + spread_MTD_pce

            worksheet.write(last_pce_row, 3, rtd_MTD_pce, fmt_pct_blue3)
            worksheet.write(last_pce_row, 4, dias_MTD_pce, fmt_dias_v)
            #se coloca el formato para toda la linea de spread
            for col_idx in range(n_repetir-1):
                worksheet.write(last_pce_row, 5 + col_idx, "", fmt_pce_v)

            worksheet.write(last_pce_row, 4+len(list_spread_anual), spread_MTD_pce, fmt_pce_v)
            worksheet.write(last_pce_row, 5+len(list_spread_anual), core_sum_MTD, fmt_total_vf)
            worksheet.write(last_pce_row, 6+len(list_spread_anual), "MTD", values_v)
            
            

            # --------- 3. SECCIÓN DE RESULTADOS POR PERIODICIDAD ---------
            # Espacio limpio antes de iniciar la tabla
            res_start_row = last_pce_row + 4
            
            # Forzamos a que use 'n_repetir' para mantener las mismas columnas de arriba
            n_columnas_spread = n_repetir

            # Poner las lineas que corresponden al inicio de la tabla final
            for i in range(6+n_columnas_spread):#col_num, col_name in enumerate(headers_calculos):
                worksheet.write(res_start_row, i, "", fmt_start_table)
                
            current_row = res_start_row + 1
            
            # --- CONSTRUCCIÓN DE LA ESCALERA DE SPREADS DESDE "SI" ---
            fechas_cambio_spread = []
            if "Fecha Inicio Reporte" in df_preview_tramos.columns:
                fechas_cambio_spread = sorted(
                    [pd.to_datetime(f, dayfirst=True).normalize() for f in df_preview_tramos["Fecha Inicio Reporte"].unique()]
                )
            
            # Acceso con clave combinada exacta
            clave_combinada = f"{entidad}_{f_name}"
            datos_fondo = resultados_fondo.get(clave_combinada, {})

            if entidad == "BBVA":
                periodicidades = ["YTD", "SI", "3M", "6M", "12M", "Since New Strategy Inception", "Since FA became IM"]
            else:
                periodicidades = ["YTD", "SI", "3M", "6M", "12M", "Since New Strategy Inception"]
            
            for periodo in periodicidades:
                if periodo not in datos_fondo:
                    continue
                
                info_periodo = datos_fondo[periodo]
                tramos = info_periodo.get("Tramos", [])

                #selección de formatos para totales si la longitud de los tramos es mayor a 1
                #se estaría seleccionando el formarto correspondiente
                format_border = fmt_lbl_border if len(tramos)>1 else fmt_lbl_border2
                format_date = fmt_date_border if len(tramos)>1 else fmt_date_border2
                format_pce_data = fmt_data_border if len(tramos)>1 else fmt_total_pce_bg
                format_dias_data = fmt_int_border if len(tramos)>1 else fmt_total_dias_bg
                format_spread = fmt_spread_border if len(tramos)>1 else fmt_total_spread_empty
                format_core_spread = fmt_data_border_core if len(tramos)>1 else fmt_total_pce_spread_bg



                totales_periodo = info_periodo.get("Totales", {}) #diccionario de los valores totales
                if not tramos:
                    continue
                
                for idx, tramo in enumerate(tramos):
                    # Nombre del periodo (ej. "YTD") solo en la primera celda del tramo
                    worksheet.write(current_row, 0, periodo if idx == 0 else "", format_border)
                    
                    # Convertir fechas nativas asegurando el formato Día/Mes/Año (dayfirst=True)
                    f_ini = pd.to_datetime(tramo["Fecha Inicio Reporte"], dayfirst=True).to_pydatetime()
                    f_fin = pd.to_datetime(tramo["Fecha Fin Reporte"], dayfirst=True).to_pydatetime()
                    
                    worksheet.write(current_row, 1, f_ini, format_date)
                    worksheet.write(current_row, 2, f_fin, format_date)
                    worksheet.write(current_row, 3, tramo["Rtdad PCE"], format_pce_data)
                    worksheet.write(current_row, 4, tramo["Dias"], format_dias_data)
                    
                    # --- IDENTIFICACIÓN DEL ESCALÓN DE SPREAD ---
                    # fecha_inicio_tramo = pd.to_datetime(tramo["Fecha Inicio Reporte"]).normalize()
                    fecha_inicio_tramo = pd.to_datetime(tramo["Fecha Inicio Reporte"], dayfirst=True).normalize()
                    active_idx = 0
                    
                    if len(fechas_cambio_spread) > 0:
                        for idx_s, start_date_spread in enumerate(fechas_cambio_spread):
                            next_start_date = None
                            if idx_s + 1 < len(fechas_cambio_spread):
                                next_start_date = fechas_cambio_spread[idx_s + 1]
                            
                            if fecha_inicio_tramo >= start_date_spread:
                                if next_start_date is None or fecha_inicio_tramo < next_start_date:
                                    active_idx = idx_s
                                    break
                    else:
                        active_idx = min(idx, n_columnas_spread - 1)

                    # Pintamos dinámicamente las columnas de Spread en Escalera
                    for col_idx in range(n_columnas_spread):
                        col_dest = 5 + col_idx
                        if col_idx == active_idx:
                            worksheet.write(current_row, col_dest, tramo.get("Spread Devengado", 0), format_spread)
                        else:
                            worksheet.write(current_row, col_dest, "", format_spread) # Vacío
                    
                    # PCE+Spread en la última columna de datos del tramo
                    col_pce_spread = 5 + n_columnas_spread
                    pce_s_val = tramo.get("PCE+Spread", tramo.get("PCE+S", 0))
                    worksheet.write(current_row, col_pce_spread, pce_s_val, format_core_spread)
                    
                    current_row += 1
                
                # --- FILA DE TOTALES (Escribiendo directamente los valores calculados) ---
                #si la longitud de tramos es mayor a 1 se muestran los formatos de totales para
                #la periodicidad correspondiente
                if len(tramos)>1:
                    worksheet.write(current_row, 0, f"{periodo} Total", fmt_total_lbl_clean)
                    worksheet.write(current_row, 1, "", fmt_total_lbl_clean)
                    worksheet.write(current_row, 2, "", fmt_total_lbl_clean)
                    
                    # 1. Rtdad PCE Total (Azul)
                    rtdad_pce_total = totales_periodo.get("Rtdad PCE Total", 0)
                    worksheet.write(current_row, 3, rtdad_pce_total, fmt_total_pce_bg)
                    
                    # 2. Días Totales (Verde claro)
                    dias_totales = totales_periodo.get("Dias Totales", 0)
                    worksheet.write(current_row, 4, dias_totales, fmt_total_dias_bg)
                    
                    # 3. Columnas intermedias vacías para los spreads
                    for col_idx in range(n_columnas_spread):
                        worksheet.write(current_row, 5 + col_idx, "", fmt_total_spread_empty)
                    
                    # 4. PCE+ Spread Total (Verde oscuro)
                    col_pce_spread = 5 + n_columnas_spread
                    pce_spread_total = totales_periodo.get("PCE+Spread Total", totales_periodo.get("PCE+S Total", 0))
                    worksheet.write(current_row, col_pce_spread, pce_spread_total, fmt_total_pce_spread_bg)

                # se suma un renglón dendiendo si la longitud de tramos es mayor a 1
                if len(tramos)>1:
                    current_row += 1
                else:
                    current_row = current_row

            
                
            # ancho de las columnas
            worksheet.set_column("A:A", 27)
            worksheet.set_column("B:C", 17)
            worksheet.set_column("D:D", 15)
            worksheet.set_column("E:E", 18)
            worksheet.set_column("F:Z", 18)

            #inmovilizar la fila superior
            worksheet.freeze_panes(14, 0)
            
    output.seek(0)
    return output

def generar_reportes_PCE(df_prices, resultados_pce, spreads_clean, fecha_fin, entidades_select):
    """
    Orquesta la generación de reportes individuales o agrupados basados en la selección de la UI.
    """
    config_fondos = {
        "BBVA": {
            "funds": ["AGT", "STRAT"],
            "tipo": "agrupado"
        },
        "MS": {
            "funds": ["A", "B"],
            "tipo": "agrupado"
        },
        "ROTH": {
            "funds": ["A"],
            "tipo": "individual"
        },
        "SAM": {
            "funds": ["Tur & Nab"],
            "tipo": "individual"
        },
        "WHO": {
            "funds": ["A"],
            "tipo": "individual"
        },
        "NSF": {
            "funds": ["A", "B"],
            "tipo": "agrupado"
        },
        "WSG": {
            "funds": ["A","B"],
            "tipo": "agrupado"
        }
    }
    
    st.markdown("<h3 style='color: #1D59A9;'>Download Reports</h3>", unsafe_allow_html=True)
    
    for entidad, info in config_fondos.items():
        if entidad in entidades_select:
            if info["tipo"] == "agrupado":
                # Agrupado: Genera un solo archivo con pestañas para cada fondo de la lista
                excel_data = excel_pce_format(
                    df_prices=df_prices,
                    resultados_fondo=resultados_pce,
                    entidad=entidad,
                    fondos_list=info["funds"],
                    spreads_clean=spreads_clean,
                    end_date=fecha_fin
                )
                
                # Renderiza el botón de descarga en Streamlit
                nombre_archivo = f"INFLATION (US PCE+%)_{fecha_fin.strftime('%B %Y')} {entidad}.xlsx"
                st.download_button(
                    label=f"Download Report {entidad}",
                    data=excel_data,
                    file_name=nombre_archivo,
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    key=f"btn_{entidad}"
                )
            else:
                # Individual: Genera un archivo Excel único por cada fondo
                for fund in info["funds"]:
                    excel_data = excel_pce_format(
                        df_prices=df_prices,
                        resultados_fondo=resultados_pce,
                        entidad=entidad,
                        fondos_list=[fund],
                        spreads_clean=spreads_clean,
                        end_date=fecha_fin
                    )
                    
                    nombre_archivo = f"INFLATION (US PCE+%)_{fecha_fin.strftime('%B %Y')} {entidad}.xlsx"
                    st.download_button(
                        label=f"Download Report {entidad}",
                        data=excel_data,
                        file_name=nombre_archivo,
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        key=f"btn_{entidad}_{fund}"
                    )




