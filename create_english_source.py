import csv

mapping = {
    # Makanan subjects
    "makanannya": "the food", "makanan": "food", "rasanya": "the taste", "rasa makanannya": "the taste of the food",
    "soto": "the soup", "ayam gorengnya": "the fried chicken", "nasi gorengnya": "the fried rice",
    "porsinya": "the portion", "kualitas makanannya": "the food quality", "menunya": "the menu",
    
    # Makanan adjectives
    "enak": "delicious", "lezat": "tasty", "nikmat": "yummy", "mantap": "great", "gurih": "savory",
    "bagus": "good", "pas": "perfect", "memuaskan": "satisfying", "juara": "excellent", "segar": "fresh",
    "istimewa": "special", "top": "top-notch",
    "hambar": "bland", "buruk": "bad", "tidak enak": "not delicious", "basi": "stale", "keras": "hard",
    "mengecewakan": "disappointing", "jelek": "terrible", "kurang": "lacking", "kurang enak": "not tasty",
    "pahit": "bitter", "aneh": "strange",

    # Pelayanan subjects
    "pelayanannya": "the service", "pelayannya": "the waiter", "servisnya": "the service",
    "layanannya": "the service", "stafnya": "the staff", "karyawannya": "the employees",
    "masnya": "the waiter", "mbaknya": "the waitress", "waitersnya": "the waiters", "kasirnya": "the cashier",
    
    # Pelayanan adjectives
    "ramah": "friendly", "cepat": "fast", "baik": "good", "oke": "okay", "sopan": "polite",
    "cekatan": "efficient", "helpful": "helpful", "sigap": "responsive", "tanggap": "tangible",
    "lambat": "slow", "lama": "slow", "kasar": "rude", "jutek": "unfriendly", "lelet": "very slow",
    "cuek": "indifferent", "kurang ramah": "not friendly", "lamban": "slow",

    # Harga subjects
    "harganya": "the price", "harga": "price", "biayanya": "the cost", "tarifnya": "the rates",
    "bayarnya": "the payment", "ongkosnya": "the cost",
    
    # Harga adjectives
    "murah": "cheap", "terjangkau": "affordable", "bersahabat": "friendly", "sepadan": "worth it",
    "worth it": "worth it", "murmer": "budget-friendly", "wajar": "reasonable",
    "mahal": "expensive", "kemahalan": "overpriced", "overprice": "overpriced", "tidak masuk akal": "unreasonable",
    "menguras kantong": "pocket-draining", "terlalu mahal": "too expensive", "selangit": "sky-high",

    # Suasana subjects
    "tempatnya": "the place", "suasananya": "the atmosphere", "kafenya": "the cafe",
    "restorannya": "the restaurant", "AC nya": "the AC", "mejanya": "the table", "toiletnya": "the toilet",
    "suasana": "atmosphere", "ruangannya": "the room", "interiornya": "the interior",
    
    # Suasana adjectives
    "nyaman": "comfortable", "bersih": "clean", "wangi": "fragrant", "estetik": "aesthetic",
    "dingin": "cool", "rapi": "neat", "cozy": "cozy", "keren": "cool", "indah": "beautiful", "asri": "scenic",
    "kotor": "dirty", "bau": "smelly", "berisik": "noisy", "panas": "hot", "jorok": "filthy",
    "tidak nyaman": "uncomfortable", "sempit": "cramped", "kumuh": "shabby", "pengap": "stuffy",

    # Adverbs & words
    "sangat": "very", "banget": "very", "sekali": "very", "sungguh": "really",
    "lumayan": "quite", "cukup": "enough", "super": "super", "agak": "slightly",
    "terlalu": "too", "tidak": "not", "kurang": "less"
}

def translate_phrase(text):
    words = text.split()
    translated_words = []
    i = 0
    while i < len(words):
        # check pairs like "tidak enak", "kurang ramah", "terlalu mahal", "tidak masuk akal", "menguras kantong"
        if i < len(words) - 1 and f"{words[i]} {words[i+1]}" in mapping:
            translated_words.append(mapping[f"{words[i]} {words[i+1]}"])
            i += 2
        elif i < len(words) - 2 and f"{words[i]} {words[i+1]} {words[i+2]}" in mapping:
            translated_words.append(mapping[f"{words[i]} {words[i+1]} {words[i+2]}"])
            i += 3
        else:
            word = words[i]
            translated_words.append(mapping.get(word, word))
            i += 1
    
    # Re-order if very/too comes after adjective (like "enak banget" -> "very delicious")
    # In Indonesian, "enak banget" = adjective + adverb. In English, it is adverb + adjective.
    if len(translated_words) == 3:
        # e.g., ["the food", "delicious", "very"] -> ["the food", "very", "delicious"]
        if translated_words[2] in ["very", "really", "quite", "enough", "super", "slightly", "too"]:
            translated_words = [translated_words[0], translated_words[2], translated_words[1]]
    return " ".join(translated_words)

# Read original and write English
with open("restaurant_absa_data.csv", "r", encoding="utf-8") as infile, \
     open("restaurant_absa_data_en.csv", "w", newline="", encoding="utf-8") as outfile:
    
    reader = csv.DictReader(infile)
    writer = csv.DictWriter(outfile, fieldnames=["review_id", "review_text", "category"])
    writer.writeheader()
    
    for row in reader:
        translated_text = translate_phrase(row["review_text"])
        # category like Makanan_Positif -> Food_Positive (or keep same category)
        # To match SemEval aspects: Makanan=Food, Pelayanan=Service, Harga=Price, Suasana=Ambience
        # Sentiment: Positif=Positive, Negatif=Negative
        cat = row["category"]
        cat = cat.replace("Makanan", "Food").replace("Pelayanan", "Service").replace("Harga", "Price").replace("Suasana", "Ambience")
        cat = cat.replace("Positif", "Positive").replace("Negatif", "Negative")
        
        writer.writerow({
            "review_id": row["review_id"],
            "review_text": translated_text,
            "category": cat
        })

print("English source dataset restaurant_absa_data_en.csv generated!")
