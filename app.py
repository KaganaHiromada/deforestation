import streamlit as st
import geopandas as gpd
import pandas as pd
import glob
import os
import folium
from streamlit_folium import st_folium
import plotly.express as px

st.set_page_config(page_title="Dashboard Alert Deforestasi", layout="wide")
st.title("🛰️ Dashboard Monitoring Alert Deforestasi (Sentinel-1 & Sentinel-2)")

NAMA_BULAN = {
    1: "Januari", 2: "Februari", 3: "Maret", 4: "April",
    5: "Mei", 6: "Juni", 7: "Juli", 8: "Agustus",
    9: "September", 10: "Oktober", 11: "November", 12: "Desember"
}

# 1. Deteksi Tahun yang Tersedia dari File data/alerts_*.fgb
files = sorted(glob.glob("data/alerts_*.fgb"), reverse=True)
if not files:
    st.warning("Belum ada data alert. Jalankan GitHub Action terlebih dahulu.")
    st.stop()

years = [int(os.path.basename(f).split('_')[1].split('.')[0]) for f in files]

# 2. Sidebar Filter Tahun & Bulan
st.sidebar.header("Filter Periode")
selected_year = st.sidebar.selectbox("Pilih Tahun", years)

@st.cache_data(ttl=3600)
def load_year_data(year):
    return gpd.read_file(f"data/alerts_{year}.fgb")

gdf_year = load_year_data(selected_year)
available_months = sorted(gdf_year['month'].unique())

month_options = ["Semua Bulan"] + [NAMA_BULAN[m] for m in available_months]
selected_month_label = st.sidebar.selectbox("Pilih Bulan", month_options)

# Filter DataFrame berdasarkan pilihan bulan
if selected_month_label == "Semua Bulan":
    gdf_filtered = gdf_year.copy()
else:
    month_num = [k for k, v in NAMA_BULAN.items() if v == selected_month_label][0]
    gdf_filtered = gdf_year[gdf_year['month'] == month_num]

# 3. Ringkasan Metrik Utama
col1, col2, col3 = st.columns(3)
col1.metric("Total Luas Alert (Ha)", f"{gdf_filtered['area_ha'].sum():,.2f} Ha")
col2.metric("Jumlah Poligon Alert", f"{len(gdf_filtered):,} Titik/Area")
confirmed_ha = gdf_filtered[gdf_filtered['source'] == 'S1 + S2 Confirmed']['area_ha'].sum()
col3.metric("Terkonfirmasi S1 + S2", f"{confirmed_ha:,.2f} Ha")

# 4. Layout Peta & Grafik Tren Bulanan
left_col, right_col = st.columns([1.4, 1])

with left_col:
    st.subheader(f"Peta Sebaran Alert ({selected_month_label} {selected_year})")
    center = gdf_filtered.geometry.unary_union.centroid
    m = folium.Map(location=[center.y, center.x], zoom_start=11, tiles="Esri.WorldImagery")

    def style_fn(feature):
        src = feature['properties']['source']
        return {
            'fillColor': '#ff2a2a' if src == 'S1 + S2 Confirmed' else '#ffa500',
            'color': '#ff2a2a' if src == 'S1 + S2 Confirmed' else '#ffa500',
            'weight': 1.5,
            'fillOpacity': 0.55
        }

    folium.GeoJson(
        gdf_filtered,
        style_function=style_fn,
        tooltip=folium.GeoJsonTooltip(
            fields=['period', 'area_ha', 'source'],
            aliases=['Periode:', 'Luas (Ha):', 'Sumber Deteksi:']
        )
    ).add_to(m)
    st_folium(m, width=None, height=500, returned_objects=[])

with right_col:
    st.subheader(f"Tren Luas Alert Bulanan ({selected_year})")
    monthly_summary = (
        gdf_year.groupby(['month', 'source'])['area_ha']
        .sum()
        .reset_index()
    )
    monthly_summary['Bulan'] = monthly_summary['month'].map(NAMA_BULAN)
    fig = px.bar(
        monthly_summary,
        x='Bulan',
        y='area_ha',
        color='source',
        labels={'area_ha': 'Luas (Hektar)', 'source': 'Sumber'},
        color_discrete_map={'S1 + S2 Confirmed': '#ff2a2a', 'S1 Radar Only': '#ffa500'}
    )
    st.plotly_chart(fig, use_container_width=True)

