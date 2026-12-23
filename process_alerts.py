import ee
import json
import os
import pandas as pd
import geopandas as gpd
from datetime import datetime, timedelta
from dateutil.relativedelta import relativedelta
import shapely

# 1. Autentikasi GEE Service Account
service_account_info = json.loads(os.environ['GEE_SERVICE_ACCOUNT_JSON'])
credentials = ee.ServiceAccountCredentials(
    service_account_info['client_email'],
    key_data=json.dumps(service_account_info)
)
ee.Initialize(credentials)


# 2. Load & bersihkan AOI dari file lokal di repositori
aoi_gdf = gpd.read_file('data/aoi.geojson').to_crs('EPSG:4326')

# Hapus baris jika ada geometri yang kosong/null
aoi_gdf = aoi_gdf[aoi_gdf.geometry.notnull() & ~aoi_gdf.geometry.is_empty].copy()

# Perbaiki geometri tidak valid (self-intersection) & paksa jadi 2D (hapus koordinat Z)
aoi_gdf['geometry'] = aoi_gdf.geometry.make_valid()
aoi_gdf['geometry'] = shapely.force_2d(aoi_gdf.geometry)

# Gabungkan semua poligon menjadi satu objek geometri GEE
unified_geom = aoi_gdf.geometry.union_all()
aoi_ee = ee.Geometry(unified_geom.__geo_interface__)


# 3. Tentukan Bulan Target (Otomatis memproses bulan lalu agar data 1 bulan penuh tersedia)
today = datetime.utcnow()
target_date = today - relativedelta(months=1)
target_year = target_date.year
target_month = target_date.month

start_curr = datetime(target_year, target_month, 1)
end_curr = start_curr + relativedelta(months=1)

# Baseline: 3 bulan sebelum bulan target
start_base = start_curr - relativedelta(months=3)
end_base = start_curr

print(f"Memproses Alert Deforestasi Periode: {target_year}-{target_month:02d}")

# 4. Pemrosesan Sentinel-1 (Radar SAR - VH Backscatter)
def get_s1_median(start, end):
    s1 = (ee.ImageCollection('COPERNICUS/S1_GRD')
          .filterBounds(aoi_ee)
          .filterDate(start.strftime('%Y-%m-%d'), end.strftime('%Y-%m-%d'))
          .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VH'))
          .filter(ee.Filter.eq('instrumentMode', 'IW'))
          .select('VH'))
    # Focal median sederhana untuk meredam speckle noise radar
    return s1.median().focal_median(30, 'circle', 'meters').clip(aoi_ee)

s1_base = get_s1_median(start_base, end_base)
s1_curr = get_s1_median(start_curr, end_curr)
# Penurunan backscatter VH > 2.5 dB mengindikasikan hilangnya kanopi
s1_loss = s1_curr.subtract(s1_base).lt(-2.5)

# 5. Pemrosesan Sentinel-2 (Optik + Cloud Score+ Konfirmasi)
def mask_s2_nbr(image):
    mask = image.select('cs_cdf').gte(0.60)
    scaled = image.updateMask(mask).divide(10000)
    nbr = scaled.normalizedDifference(['B8', 'B12']).rename('NBR')
    return nbr

def get_s2_nbr(start, end):
    s2 = (ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
          .filterBounds(aoi_ee)
          .filterDate(start.strftime('%Y-%m-%d'), end.strftime('%Y-%m-%d')))
    cs = (ee.ImageCollection('GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED')
          .filterBounds(aoi_ee)
          .filterDate(start.strftime('%Y-%m-%d'), end.strftime('%Y-%m-%d')))
    return s2.linkCollection(cs, ['cs_cdf']).map(mask_s2_nbr).median().clip(aoi_ee)

s2_base = get_s2_nbr(start_base, end_base)
s2_curr = get_s2_nbr(start_curr, end_curr)
# Penurunan NBR > 0.15 mengonfirmasi pembukaan lahan/hilangnya vegetasi
s2_loss = s2_curr.subtract(s2_base).lt(-0.15)

# 6. Fusi S1 + S2 & Klasifikasi Tingkat Kepercayaan
# Kelas 1: S1 Only (Radar terdeteksi, optik tertutup awan/belum turun signifikan)
# Kelas 2: S1 + S2 Confirmed (Terdeteksi radar DAN terkonfirmasi optik)
alert_raster = ee.Image(0).where(s1_loss, 1).where(s1_loss.And(s2_loss), 2).selfMask()

# Filter minimal luas klaster (minimal 25 piksel pada skala 10m = ~0.25 Hektar)
connected = alert_raster.connectedPixelCount(100, True)
filtered_alert = alert_raster.updateMask(connected.gte(25)).rename('alert_class')

# 7. Konversi Raster ke Poligon Vektor di Server GEE
vectors = filtered_alert.reduceToVectors(
    geometry=aoi_ee,
    scale=10,
    geometryType='polygon',
    eightConnected=True,
    labelProperty='alert_class',
    maxPixels=1e13
)

# Tarik hasil vektor ke GeoDataFrame
features = vectors.getInfo()['features']
output_path = f"data/alerts_{target_year}.fgb"

if len(features) > 0:
    new_gdf = gpd.GeoDataFrame.from_features(features, crs='EPSG:4326')
    # Hitung luas dalam hektar menggunakan proyeksi Equal Area (World Cylindrical Equal Area / EPSG:6933)
    new_gdf['area_ha'] = (new_gdf.to_crs('EPSG:6933').geometry.area / 10000).round(2)
    new_gdf['year'] = target_year
    new_gdf['month'] = target_month
    new_gdf['period'] = f"{target_year}-{target_month:02d}"
    new_gdf['source'] = new_gdf['alert_class'].map({
        1: 'S1 Radar Only',
        2: 'S1 + S2 Confirmed'
    })
    new_gdf = new_gdf[['year', 'month', 'period', 'area_ha', 'source', 'geometry']]

    # Gabungkan dengan data tahun berjalan jika file sudah ada (Idempotent)
    if os.path.exists(output_path):
        existing_gdf = gpd.read_file(output_path)
        existing_gdf = existing_gdf[existing_gdf['month'] != target_month]
        final_gdf = pd.concat([existing_gdf, new_gdf], ignore_index=True)
    else:
        final_gdf = new_gdf

    final_gdf.to_file(output_path, driver='FlatGeobuf')
    print(f"Berhasil menyimpan {len(new_gdf)} poligon alert ke {output_path}")
else:
    print("Tidak ditemukan indikasi deforestasi baru pada bulan ini.")

