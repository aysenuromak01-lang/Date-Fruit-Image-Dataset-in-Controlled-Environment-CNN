import streamlit as st  
from tensorflow.keras.models import load_model
from PIL import Image
import numpy as np

# 1. Kaydedilen hurma modelinizi yükleyin (Lütfen modelinizin gerçek tam yolunu yazın)
model = load_model('hurma_model.h5')

def process_image(img):
    # Modelinizin eğitim aşamasındaki hedef boyutuna göre (170x170) yeniden boyutlandırıyoruz
    img = img.resize((64, 64))
    img = np.array(img, dtype=np.float32)
    
    # RGB'den BGR'ye dönüşüm (Görüntü okuma kütüphanenizin uyumu için)
    if len(img.shape) == 3 and img.shape[2] == 3:
        img = img[:, :, ::-1] 
    
    # Normalize etme ve boyut genişletme
    img = img / 255.0 
    img = np.expand_dims(img, axis=0)
    return img

st.title('Hurma Çeşidi Teşhisi ve Sınıflandırma 🌴')
st.write('Bir hurma resmi yükleyin, model türünü tahmin etsin!')

file = st.file_uploader('Bir hurma resmi yükle', type=['jpg', 'jpeg', 'png'])

if file is not None: 
    img = Image.open(file)
    st.image(img, caption='Yüklenen Hurma Resmi')
    
    # Resmi işle ve tahmin al
    image = process_image(img)
    prediction = model.predict(image)
    
    # En yüksek olasılıklı sınıfı seç (9 sınıf içinden)
    predicted_class_idx = np.argmax(prediction, axis=1)[0]
    
    # Modelin tahmin güven oranı (Olasılık yüzdesi)
    confidence = np.max(prediction) * 100
    
    # Hurma sınıf isimleri listesi (Klasör sıralamanızla birebir aynı olmalıdır)
    class_names = ['Ajwa', 'Galaxy', 'Medjool', 'Meneifi', 'Nabtat_Ali', 'Rutab', 'Shaishe', 'Sokari', 'Sugaey']
    
    # Sonucu ekrana basma
    st.success(f"Tahmin Sonucu: **{class_names[predicted_class_idx]}** (%{confidence:.2f} Güven Oranı)")
    
    # Tüm hurma türlerinin olasılık dağılımını göster
    with st.expander("Tüm Olasılık Dağılımlarını Gör"):
        for name, prob in zip(class_names, prediction[0]):
            st.write(f"{name}: %{prob*100:.2f}")
