import csv
import random

# Keyword dictionary — SINGLE aspect per sentence only
vocabulary = {
    "Makanan": {
        "subjects": ["makanannya", "makanan", "rasanya", "rasa makanannya", "soto", "ayam gorengnya", "nasi gorengnya", "porsinya", "kualitas makanannya", "menunya"],
        "pos_adj": ["enak", "lezat", "nikmat", "mantap", "gurih", "bagus", "pas", "memuaskan", "juara", "segar", "istimewa", "top"],
        "neg_adj": ["hambar", "buruk", "tidak enak", "basi", "keras", "mengecewakan", "jelek", "kurang", "kurang enak", "pahit", "aneh"]
    },
    "Pelayanan": {
        "subjects": ["pelayanannya", "pelayannya", "servisnya", "layanannya", "stafnya", "karyawannya", "masnya", "mbaknya", "waitersnya", "kasirnya"],
        "pos_adj": ["bagus", "ramah", "cepat", "memuaskan", "baik", "oke", "sopan", "cekatan", "helpful", "sigap", "tanggap"],
        "neg_adj": ["buruk", "lambat", "lama", "kasar", "jutek", "jelek", "lelet", "mengecewakan", "cuek", "kurang", "kurang ramah", "lamban"]
    },
    "Harga": {
        "subjects": ["harganya", "harga", "biayanya", "tarifnya", "bayarnya", "ongkosnya"],
        "pos_adj": ["murah", "terjangkau", "bersahabat", "pas", "sepadan", "worth it", "bagus", "murmer", "oke", "wajar"],
        "neg_adj": ["mahal", "kemahalan", "overprice", "buruk", "tidak masuk akal", "menguras kantong", "jelek", "kurang", "terlalu mahal", "selangit"]
    },
    "Suasana": {
        "subjects": ["tempatnya", "suasananya", "kafenya", "restorannya", "AC nya", "mejanya", "toiletnya", "suasana", "ruangannya", "interiornya"],
        "pos_adj": ["nyaman", "bersih", "bagus", "wangi", "estetik", "dingin", "rapi", "cozy", "keren", "indah", "asri"],
        "neg_adj": ["kotor", "bau", "berisik", "panas", "buruk", "jorok", "jelek", "tidak nyaman", "sempit", "kurang", "kumuh", "pengap"]
    }
}

adverbs_pos = ["", "sangat", "banget", "sekali", "sungguh", "lumayan", "cukup", "super"]
adverbs_neg = ["", "sangat", "banget", "sekali", "sungguh", "agak", "cukup", "terlalu"]

def generate_sentence(aspect, sentiment):
    subject = random.choice(vocabulary[aspect]["subjects"])
    if sentiment == "Positif":
        adj = random.choice(vocabulary[aspect]["pos_adj"])
        adverb = random.choice(adverbs_pos)
    else:
        adj = random.choice(vocabulary[aspect]["neg_adj"])
        adverb = random.choice(adverbs_neg)
    
    if adverb in ["banget", "sekali"]:
        return f"{subject} {adj} {adverb}"
    elif adverb:
        return f"{subject} {adverb} {adj}"
    else:
        return f"{subject} {adj}"

data = []
# Generate 8000 single-aspect reviews (1000 per class)
for aspect in vocabulary.keys():
    for sentiment in ["Positif", "Negatif"]:
        for i in range(1000):
            sentence = generate_sentence(aspect, sentiment)
            label = f"{aspect}_{sentiment}"
            data.append({"review_id": f"R-{len(data)+1000}", "review_text": sentence, "category": label})

# Shuffle
random.shuffle(data)

with open("restaurant_absa_data.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["review_id", "review_text", "category"])
    writer.writeheader()
    for row in data:
        writer.writerow(row)

print(f"Dataset restaurant_absa_data.csv dibuat dengan {len(data)} data single-aspect!")
