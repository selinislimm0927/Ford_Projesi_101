import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors

# --- SAYFA AYARLARI ---
st.set_page_config(page_title="Araç Fiyatlama Motoru", layout="wide")

# --- 1. ARKA PLAN: MODEL VE VERİ YÜKLEME ---
# --- 1. ARKA PLAN: MODEL VE VERİ YÜKLEME ---
@st.cache_resource
def load_models():
    # GitHub'a yüklediğin parçaları birleştirerek ana modeli tekrar oluşturuyoruz
    with open('yapay_zeka_modeli.pkl', 'wb') as outfile:
        # Eğer 3 parçaya böldüysen range(1, 4) kalsın, 
        # eğer daha fazla parça varsa 4 yerine parça sayısının bir fazlasını yaz.
        for i in range(1, 4): 
            with open(f'model_parca_{i}.pkl', 'rb') as infile:
                outfile.write(infile.read())
    
    # Birleşen dosyayı ve sütunları yüklüyoruz
    rf = joblib.load('yapay_zeka_modeli.pkl')
    cols = joblib.load('model_sutunlari.pkl')
    return rf, cols

@st.cache_data
def load_data():
    return pd.read_csv('temiz_ford_verisi.csv')

try:
    rf_model_tam, model_sutunlari = load_models()
    df = load_data()
except Exception as e:
    st.error("⚠️ HATA: Dosyalar bulunamadı. app01.py ile dosyaların aynı klasörde olduğundan emin olun.")
    st.stop()

# --- 2. VİTRİN TASARIMI ---
st.title("🚗 Akıllı Otomotiv Karar Destek Sistemi")
st.markdown("Yapay Zeka Destekli Anlık Fiyat Değerlemesi ve Çapraz Satış Öneri Motoru")
st.divider()

st.sidebar.header("🔍 Araç Özelliklerini Girin")

# Kullanıcı girişleri dinamik olarak veri setinden çekiliyor
secilen_model = st.sidebar.selectbox("Model", df['model'].unique())
secilen_yil = st.sidebar.slider("Yıl", min_value=int(df['year'].min()), max_value=int(df['year'].max()), value=2018)
secilen_km = st.sidebar.number_input("Kilometre", min_value=0, max_value=300000, value=50000, step=5000)
secilen_vites = st.sidebar.selectbox("Vites Türü", df['transmission'].unique())
secilen_yakit = st.sidebar.selectbox("Yakıt Türü", df['fuelType'].unique())
secilen_motor = st.sidebar.number_input("Motor Hacmi", min_value=0.0, max_value=5.0, value=1.5, step=0.1)
secilen_mpg = st.sidebar.number_input("Yakıt Verimliliği (MPG)", min_value=10.0, max_value=150.0, value=55.0, step=1.0)
secilen_tax = st.sidebar.number_input("Vergi (£)", min_value=0, max_value=600, value=145, step=5)

# --- 3. YAPAY ZEKA VE KNN MOTORU ---
if st.button("Fiyatı ve Alternatifleri Hesapla 🚀"):
    with st.spinner("Yapay zeka pazar analizi yapıyor..."):
        
        # A. KULLANICI VERİSİNİ AL VE MODEL İÇİN HAZIRLA
        input_dict = {
            'model': secilen_model, 'year': secilen_yil,
            'transmission': secilen_vites, 'mileage': secilen_km,
            'fuelType': secilen_yakit, 'tax': secilen_tax,
            'mpg': secilen_mpg, 'engineSize': secilen_motor
        }
        input_df = pd.DataFrame([input_dict])
        input_encoded = pd.get_dummies(input_df)
        
        # Eksik sütunları 0 ile doldurup matrisi orijinal modelle eşleştiriyoruz
        for col in model_sutunlari:
            if col not in input_encoded.columns:
                input_encoded[col] = 0
        input_encoded = input_encoded[model_sutunlari]
        
        # B. FİYAT TAHMİNİ
        tahmin_fiyat = rf_model_tam.predict(input_encoded)[0]
        st.success(f"### 🎯 Yapay Zeka Değerlemesi: £{tahmin_fiyat:,.0f}")
        
        st.subheader("💡 Müşteriye Sunulacak Bütçe Dostu Alternatifler")
        
        # C. KADEMELİ ÖNERİ MOTORU (KNN)
        aday_havuzu = df[df['price'] < tahmin_fiyat].copy()
        
        if len(aday_havuzu) < 3:
            st.warning("Bu konfigürasyonda hedeflenen fiyatın altında yeterli stok bulunmamaktadır.")
        else:
            sayisal_sutunlar = ['year', 'mileage', 'mpg', 'engineSize', 'price']
            
            hedef_arac = input_dict.copy()
            hedef_arac['price'] = tahmin_fiyat
            X_hedef = pd.DataFrame([hedef_arac])[sayisal_sutunlar]
            X_adaylar = aday_havuzu[sayisal_sutunlar]
            
            scaler = StandardScaler()
            X_adaylar_olcekli = scaler.fit_transform(X_adaylar)
            X_hedef_olcekli = scaler.transform(X_hedef)
            
            n_komsu = min(50, len(aday_havuzu))
            knn = NearestNeighbors(n_neighbors=n_komsu, metric='euclidean')
            knn.fit(X_adaylar_olcekli)
            
            mesafeler, indeksler = knn.kneighbors(X_hedef_olcekli)
            
            eklenen_indeksler = set()
            oneriler = []
            
            # Kategori 1
            ilk_idx = aday_havuzu.iloc[indeksler[0][0]].name
            oneriler.append(("🎯 Birebir Alternatif", ilk_idx, mesafeler[0][0]))
            eklenen_indeksler.add(ilk_idx)
            
            # Kategori 2
            bulundu_2 = False
            for i in range(1, n_komsu):
                aday_idx = aday_havuzu.iloc[indeksler[0][i]].name
                fiyat = df.loc[aday_idx, 'price']
                if (fiyat <= tahmin_fiyat * 0.97 or (tahmin_fiyat - fiyat) >= 200) and aday_idx not in eklenen_indeksler:
                    oneriler.append(("⚖️ Mantıklı Takas", aday_idx, mesafeler[0][i]))
                    eklenen_indeksler.add(aday_idx)
                    bulundu_2 = True
                    break
            if not bulundu_2:
                for i in range(1, n_komsu):
                    aday_idx = aday_havuzu.iloc[indeksler[0][i]].name
                    if aday_idx not in eklenen_indeksler:
                        oneriler.append(("⚖️ Mantıklı Takas (En Yakın)", aday_idx, mesafeler[0][i]))
                        eklenen_indeksler.add(aday_idx)
                        break
                        
            # Kategori 3
            bulundu_3 = False
            for i in range(1, n_komsu):
                aday_idx = aday_havuzu.iloc[indeksler[0][i]].name
                fiyat = df.loc[aday_idx, 'price']
                if (fiyat <= tahmin_fiyat * 0.92 or (tahmin_fiyat - fiyat) >= 600) and aday_idx not in eklenen_indeksler:
                    oneriler.append(("💰 Maksimum Tasarruf", aday_idx, mesafeler[0][i]))
                    eklenen_indeksler.add(aday_idx)
                    bulundu_3 = True
                    break
            if not bulundu_3:
                for i in range(1, n_komsu):
                    aday_idx = aday_havuzu.iloc[indeksler[0][i]].name
                    if aday_idx not in eklenen_indeksler:
                        oneriler.append(("💰 Maksimum Tasarruf (En Yakın)", aday_idx, mesafeler[0][i]))
                        eklenen_indeksler.add(aday_idx)
                        break

            # D. SONUÇLARI EKRANDA YAN YANA GÖSTERME
            col1, col2, col3 = st.columns(3)
            sutunlar = [col1, col2, col3]
            
            for idx, (kategori, gercek_idx, uzaklik) in enumerate(oneriler):
                alt_arac = df.loc[gercek_idx]
                fiyat_avantaji = tahmin_fiyat - alt_arac['price']
                benzerlik = max(0, round(100 - (uzaklik * 15), 1))
                
                with sutunlar[idx]:
                    st.info(f"**{kategori}**")
                    st.metric(label="Satış Fiyatı", value=f"£{alt_arac['price']:,}", delta=f"Cepte Kalan: £{fiyat_avantaji:,.0f}")
                    st.write(f"**Model:** {alt_arac['model']}")
                    st.write(f"**Yıl:** {alt_arac['year']}")
                    st.write(f"**Km:** {alt_arac['mileage']:,}")
                    st.progress(benzerlik / 100, text=f"Benzerlik: %{benzerlik}")