import pandas as pd
import time
from deep_translator import GoogleTranslator

def main():
    print("Membaca dataset Bahasa Inggris: restaurant_absa_data_en.csv...")
    df = pd.read_csv('restaurant_absa_data_en.csv')
    
    # Inisialisasi translator (EN -> ID)
    translator = GoogleTranslator(source='en', target='id')
    
    translated_texts = []
    total = len(df)
    
    print(f"Mulai menerjemahkan {total} data ulasan dari EN ke ID...")
    
    # Batasi proses demo translation (misal 10 data pertama sebagai contoh jika ingin mendemonstrasikan secara cepat)
    # Anda bisa mematikan limit ini untuk menerjemahkan seluruh baris.
    demo_limit = 10 
    
    for idx, row in df.iterrows():
        if idx >= demo_limit:
            print(f"\n[DEMO] Terjemahan dihentikan pada baris ke-{demo_limit} untuk menghemat kuota API / waktu.")
            print("Untuk menerjemahkan seluruh data, silakan hapus atau ubah variabel `demo_limit` di kode script ini.")
            break
            
        original_text = row['review_text']
        category_en = row['category']
        
        # Menerjemahkan ulasan
        try:
            translated_text = translator.translate(original_text)
            # Map category back to Indonesian format
            category_id = category_en.replace("Food", "Makanan").replace("Service", "Pelayanan").replace("Price", "Harga").replace("Ambience", "Suasana")
            category_id = category_id.replace("Positive", "Positif").replace("Negative", "Negatif")
            
            translated_texts.append({
                'review_id': row['review_id'],
                'review_text_en': original_text,
                'review_text_id': translated_text,
                'category_en': category_en,
                'category_id': category_id
            })
            print(f"[{idx+1}/{total}] Translate: \"{original_text}\" -> \"{translated_text}\" | Aspek: {category_id}")
            
            # Delay kecil agar tidak terkena rate limit API
            time.sleep(0.5)
        except Exception as e:
            print(f"Error pada baris {idx+1}: {e}")
            break

    # Simpan hasil contoh demo translation
    if translated_texts:
        df_demo = pd.DataFrame(translated_texts)
        df_demo.to_csv('translated_sample_debug.csv', index=False)
        print("\nHasil uji coba terjemahan sampel disimpan di: 'translated_sample_debug.csv'")

if __name__ == '__main__':
    main()
