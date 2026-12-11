# Musterinin Sesi - analiz cekirdegi.
# Yorumlari okur, cumlelere boler, Bilge-embedding-1B ile konulara ve ovgu/sikayete ayirir,
# urun urun ve zaman icinde dokum cikarir. Her sey bu bilgisayarda calisir.
import json, os, re, time
from pathlib import Path

# Hicbir sey internete gitmesin
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import numpy as np
import pandas as pd

KLASOR = Path(__file__).parent
SAHTE = os.environ.get("BILGE_SAHTE") == "1"   # sadece gelistirme testi icin (modelsiz)
ACIK = os.environ.get("BILGE_ACIK") == "1"     # internete acik calisiyorsa ziyaretci verisi diske yazilmaz
_model = None

OLUMLU = "Müşteri çok memnun kalmış, övgü dolu olumlu bir yorum."
OLUMSUZ = "Müşteri memnun kalmamış, şikâyet eden olumsuz bir yorum."
# Esikler gercek modelle, cevabi bilinen 58 ornek cumle uzerinde olculerek secildi (11 Aralik 2026).
DUYGU_KAYDIRMA = 0.03  # model sikayeti ovguden daha zayif isaretliyor; terazinin sifir noktasi buraya cekildi
GENEL_PAYI = 0.07      # ...ve en yakin konu "Genel"den ancak bu kadar ondeyse (iki isletmenin gercek yorumlariyla olculdu)
ZAYIF_KONU = 0.44      # cumle hicbir konuya bu kadar bile benzemiyorsa "Genel"e gider (gercek yorumlarla olculdu)
NOTR_ESIGI = 0.02      # kaydirilmis fark bundan kucukse cumle "nötr" sayilir
COK_KONU_PAYI = 0.015  # ikinci konu birinciye bu kadar yakinsa cumle iki konuya da girer

VARSAYILAN_KONULAR = """Yemek lezzeti: yemeklerin tadı ve lezzeti, etin, pidenin, kebabın kalitesi
Tatlılar: tatlılar, kadayıf, künefe, sütlaç, baklava, cheesecake, brownie, tiramisu, pasta, dondurma
Mezeler ve salata: mezeler, piyaz, salata, ikramlar
İçecekler: kahve, çay, latte, espresso, ayran, meşrubat ve diğer içecekler
Servis hızı: siparişin gelme süresi, bekleme, servisin hızlı ya da yavaş olması
Personel ilgisi: çalışanların, garsonların ve işletme sahibinin ilgisi, güler yüzü, davranışı
Temizlik: temizlik, hijyen, tuvaletlerin ve masaların temizliği
Fiyat: fiyatlar, pahalı ya da uygun olması, paranın karşılığı
Ortam: mekanın ortamı, atmosferi, bahçesi, ferahlığı, gürültü
Otopark ve ulaşım: park yeri, otopark, vale, mekana ulaşım
Porsiyon ve çeşit: porsiyon büyüklüğü, doyuruculuk, menüdeki çeşit
Genel: genel memnuniyet, tavsiye etme, teşekkür, tekrar gelme isteği"""

# Kafe ve restoranlarda sik gecen urunler: (gorunen ad, kelime kokleri)
URUNLER = [
    ("Şiş", ["şiş"]), ("Kebap", ["kebap", "kebab"]), ("Pide", ["pide"]), ("Lahmacun", ["lahmacun"]),
    ("Piyaz", ["piyaz"]), ("Meze", ["meze"]), ("Salata", ["salata"]), ("Çorba", ["çorba"]),
    ("Kuşbaşı", ["kuşbaşı"]), ("Pirzola", ["pirzola"]), ("Antrikot", ["antrikot"]), ("Döner", ["döner"]),
    ("Köfte", ["köfte"]), ("Tavuk", ["tavuk", "tavuğ"]), ("Balık", ["balık", "balığ"]), ("Mantı", ["mantı"]),
    ("Pilav", ["pilav"]), ("Burger", ["burger"]), ("Pizza", ["pizza"]), ("Makarna", ["makarna"]),
    ("Kahvaltı", ["kahvaltı"]), ("Börek", ["börek", "böreğ"]), ("Gözleme", ["gözleme"]), ("Tost", ["tost"]),
    ("Menemen", ["menemen"]), ("Omlet", ["omlet"]), ("Sandviç", ["sandviç", "sandviç"]),
    ("Tatlı", ["tatlı"]), ("Kadayıf", ["kadayıf", "kadayıf"]), ("Künefe", ["künefe"]), ("Sütlaç", ["sütlaç", "sütlac"]),
    ("Baklava", ["baklava"]), ("Cheesecake", ["cheesecake"]), ("Brownie", ["brownie"]), ("Tiramisu", ["tiramisu"]),
    ("Waffle", ["waffle"]), ("Dondurma", ["dondurma"]), ("Pasta", ["pasta"]),
    ("Kahve", ["kahve"]), ("Latte", ["latte"]), ("Espresso", ["espresso"]), ("Çay", ["çay"]),
    ("Ayran", ["ayran"]), ("Limonata", ["limonata"]), ("Gazoz", ["gazoz"]),
]
# ---------------------------------------------------------------- isletme turleri
# Her turun kendi konu listesi ve (varsa) aranacak urun/hizmet adlari var.
GENEL_SATIR = "Genel: genel memnuniyet, tavsiye etme, teşekkür, tekrar gelme isteği"
ISLETME_TURLERI = {
    "restoran": {"ad": "Restoran ve kafe", "kalem": "ürün", "konular": VARSAYILAN_KONULAR, "urunler": URUNLER},
    "berber": {"ad": "Berber, kuaför ve güzellik", "kalem": "hizmet", "konular": f"""Sonuç ve işçilik: saç kesimi, boya, bakım ya da uygulamanın sonucu, istenen gibi olup olmadığı
Personel ilgisi: çalışanların ilgisi, güler yüzü, dinlemesi, davranışı
Randevu ve bekleme: randevu alma, sıra bekleme, işlemin süresi
Temizlik ve hijyen: salonun, havluların ve aletlerin temizliği
Fiyat: fiyatlar, pahalı ya da uygun olması, paranın karşılığı
Ortam: salonun ortamı, rahatlığı, müzik, kalabalık
{GENEL_SATIR}""", "urunler": [
        ("Saç kesimi", ["kesim", "tıraş", "traş"]), ("Sakal", ["sakal"]), ("Boya", ["boya"]), ("Röfle", ["röfle"]),
        ("Fön", ["fön"]), ("Keratin", ["keratin"]), ("Manikür", ["manikür"]), ("Pedikür", ["pedikür"]),
        ("Cilt bakımı", ["cilt"]), ("Ağda", ["ağda"]), ("Lazer", ["lazer"]), ("Kaş", ["kaş"]), ("Kirpik", ["kirpik"]),
        ("Makyaj", ["makyaj"]), ("Masaj", ["masaj"]), ("Protez tırnak", ["tırnak", "tırnağ"]), ("Gelin başı", ["gelin"])]},
    "terzi": {"ad": "Terzi, tamir ve kuru temizleme", "kalem": "hizmet", "konular": f"""İşçilik ve sonuç: yapılan işin kalitesi, özeni, sağlamlığı, istenen gibi olup olmadığı
Teslim süresi: işin ne kadar sürede bittiği, söz verilen günde teslim, gecikme
Fiyat: fiyatlar, pahalı ya da uygun olması, paranın karşılığı
İlgi ve iletişim: ustanın ve çalışanların ilgisi, güler yüzü, dürüstlüğü, açıklaması
Temizlik ve özen: ürünün temiz ve düzgün teslim edilmesi, dükkânın düzeni
{GENEL_SATIR}""", "urunler": [
        ("Tadilat", ["tadilat"]), ("Paça", ["paça"]), ("Fermuar", ["fermuar"]), ("Perde", ["perde"]),
        ("Dikim", ["dikim", "dikiş", "diktir"]), ("Daraltma", ["daralt"]), ("Kuru temizleme", ["temizleme"]),
        ("Ütü", ["ütü"]), ("Tamir", ["tamir", "onarım"]), ("Gelinlik", ["gelinli"]), ("Takım elbise", ["takım"]),
        ("Ceket", ["ceket"]), ("Pantolon", ["pantolon"]), ("Elbise", ["elbise"]), ("Ayakkabı", ["ayakkabı"]),
        ("Çanta", ["çanta"]), ("Leke", ["leke"])]},
    "market": {"ad": "Market, bakkal ve dükkân", "kalem": "ürün", "konular": f"""Ürün kalitesi ve tazelik: ürünlerin tazeliği, kalitesi, son kullanma tarihi
Ürün çeşidi: aranan ürünün bulunması, raflardaki çeşit, stok
Fiyat: fiyatlar, pahalı ya da uygun olması, indirimler, etiket ile kasa farkı
Personel ilgisi: çalışanların ilgisi, güler yüzü, yardımseverliği
Kasa ve bekleme: kasada sıra, ödeme, poşet, bekleme süresi
Temizlik ve düzen: dükkânın temizliği, rafların düzeni
Otopark ve ulaşım: park yeri, otopark, dükkâna ulaşım
{GENEL_SATIR}""", "urunler": [
        ("Meyve", ["meyve"]), ("Sebze", ["sebze"]), ("Et", ["kıyma", "kuşbaşı", "kasap"]), ("Tavuk", ["tavuk", "tavuğ"]),
        ("Balık", ["balık", "balığ"]), ("Ekmek", ["ekmek", "ekmeğ"]), ("Süt", ["süt"]), ("Peynir", ["peynir"]),
        ("Yumurta", ["yumurta"]), ("Şarküteri", ["şarküteri", "sucuk", "salam"]), ("Zeytin", ["zeytin"]),
        ("Kuruyemiş", ["kuruyemiş", "fındık", "fıstık"]), ("Temizlik ürünü", ["deterjan"]), ("İçecek", ["içecek", "meşrubat"])]},
    "otel": {"ad": "Otel ve pansiyon", "kalem": "olanak", "konular": f"""Oda ve konfor: odanın büyüklüğü, yatak, banyo, klima, eşyaların durumu
Temizlik: odanın ve ortak alanların temizliği, çarşaf ve havlular
Kahvaltı ve yemek: kahvaltı, restoran, yemeklerin lezzeti ve çeşidi
Personel ilgisi: resepsiyonun ve çalışanların ilgisi, güler yüzü, yardımseverliği
Konum ve ulaşım: otelin konumu, merkeze ve denize uzaklık, otopark
Fiyat: fiyatlar, pahalı ya da uygun olması, paranın karşılığı
Havuz ve olanaklar: havuz, plaj, spa, internet ve diğer olanaklar
Gürültü ve sessizlik: ses yalıtımı, gürültü, rahat uyuyabilme
{GENEL_SATIR}""", "urunler": [
        ("Oda", ["oda"]), ("Kahvaltı", ["kahvaltı"]), ("Havuz", ["havuz"]), ("Plaj", ["plaj"]), ("Yatak", ["yatak", "yatağ"]),
        ("Banyo", ["banyo"]), ("Klima", ["klima"]), ("İnternet", ["internet", "wifi"]), ("Otopark", ["otopark"]),
        ("Restoran", ["restoran", "restaurant"]), ("Spa", ["spa", "hamam", "sauna"]), ("Resepsiyon", ["resepsiyon"]),
        ("Manzara", ["manzara"]), ("Asansör", ["asansör"])]},
    "oto": {"ad": "Oto servis ve yıkama", "kalem": "hizmet", "konular": f"""İşçilik ve sonuç: yapılan işin kalitesi, arızanın giderilmesi, işin sağlam olması
Süre ve teslim: işin ne kadar sürdüğü, söz verilen saatte teslim, bekleme
Fiyat ve dürüstlük: fiyatlar, gereksiz işlem yapılmaması, önceden bilgi verilmesi
İlgi ve iletişim: ustanın ve çalışanların ilgisi, açıklaması, davranışı
Temizlik ve özen: aracın temiz teslim edilmesi, araca özen gösterilmesi
{GENEL_SATIR}""", "urunler": [
        ("Yıkama", ["yıkama", "yıkat"]), ("Lastik", ["lastik", "lastiğ"]), ("Bakım", ["bakım"]), ("Yağ değişimi", ["yağ"]),
        ("Fren", ["fren", "balata"]), ("Akü", ["akü"]), ("Boya", ["boya"]), ("Kaporta", ["kaporta"]), ("Motor", ["motor"]),
        ("Klima", ["klima"]), ("Rot balans", ["balans", "rot"]), ("Egzoz", ["egzoz"]), ("Cam", ["cam"]), ("Pasta cila", ["cila"])]},
    "diger": {"ad": "Başka bir iş", "kalem": "ürün", "konular": f"""Ürün ve hizmet kalitesi: alınan ürünün ya da hizmetin kalitesi, sonucu
Personel ilgisi: çalışanların ilgisi, güler yüzü, davranışı
Hız ve bekleme: işin süresi, bekleme, teslim
Fiyat: fiyatlar, pahalı ya da uygun olması, paranın karşılığı
Temizlik ve düzen: mekanın temizliği ve düzeni
Ortam: mekanın ortamı, rahatlığı, konumu
{GENEL_SATIR}""", "urunler": []},
}

# ---------------------------------------------------------------- performans karnesi
# Konular alti ortak alana toplanir; boylece her isletme turunde ayni karne cikar.
ALANLAR = [("kalite", "Ürün ve hizmet kalitesi"), ("zaman", "Hız ve zamanlama"), ("ilgi", "Müşteriyle ilgi"),
           ("temizlik", "Temizlik ve düzen"), ("fiyat", "Fiyat"), ("ortam", "Ortam ve ulaşım")]


def alan_bul(konu_adi):
    k = kucult(konu_adi)
    if "fiyat" in k: return "fiyat"
    if any(x in k for x in ("hız", "süre", "bekleme", "teslim", "randevu", "kasa")): return "zaman"
    if any(x in k for x in ("personel", "ilgi", "iletişim")): return "ilgi"
    if any(x in k for x in ("temizlik", "hijyen", "düzen")): return "temizlik"
    if any(x in k for x in ("ortam", "otopark", "konum", "gürültü", "ulaşım")): return "ortam"
    return "kalite"


# Iyilestirme onerileri: genel isletme tavsiyeleridir, model yazmaz. Once ture ozel, yoksa genel liste kullanilir.
ONERILER = {
    "kalite": {
        "genel": ["Şikâyet edilen ürün ya da işi bir hafta boyunca teslimden önce kendin kontrol et.",
                  "Aynı şikâyet tekrar ediyorsa kaynağını bul: malzeme mi, usta mı, yöntem mi değişti?",
                  "En çok övülen ürününü ölçü al; diğerlerini ona yaklaştırmak için neyin farklı olduğunu yaz."],
        "restoran": ["Şikâyet edilen yemeği bir hafta boyunca servisten önce tat; tarif ve porsiyon her vardiyada aynı mı bak.",
                     "Şikâyet belli bir güne ya da saate yığılıyorsa o vardiyadaki ustayı ve malzeme teslimatını kontrol et.",
                     "En çok övülen ürününü menüde ve girişte öne çıkar; zayıf kalan ürünü düzeltene kadar menüde geri plana al."],
        "berber": ["İşleme başlamadan önce müşteriye ne istediğini kendi cümlenle tekrar et ve onay al.",
                   "İşlem bitince aynayı ver, eksik gördüğü yeri oracıkta düzelt.",
                   "Beğenilmeyen işlemler belli bir çalışanda toplanıyorsa o işlem için birlikte çalışın."],
        "terzi": ["Teslimden önce her işi müşteri gözüyle bir kez dene ya da ölç.",
                  "Ölçüyü alırken yaz ve müşteriye göster; sonradan çıkan anlaşmazlıkların çoğu buradan gelir.",
                  "Teslimde 'bir hafta içinde beğenmezsen düzeltirim' de; küçük kusurlar şikâyete dönüşmeden gelir."],
        "otel": ["Şikâyet edilen odaları ve eşyaları listele; önce en sık adı geçeni onar.",
                 "Her oda temizliğinden sonra kısa bir kontrol listesi doldurt: klima, sıcak su, ampul, yatak.",
                 "Kahvaltıda en çok övülen ve en çok eleştirilen kalemi yaz; eleştirileni değiştir ya da kaldır."],
        "oto": ["Aracı teslim etmeden önce şikâyet edilen arızayı müşteriyle birlikte dene.",
                "Değiştirilen parçayı müşteriye göster; yapılan işi fişe tek tek yaz.",
                "Aynı araç aynı şikâyetle geri geliyorsa o işi ikinci bir ustaya kontrol ettir."],
        "market": ["Şikâyet edilen reyonu her sabah açılışta kendin kontrol et; bayat ve tarihi yaklaşan ürünü ayır.",
                   "Sık sorulup bulunamayan ürünleri kasada bir kâğıda yazdır; haftada bir siparişe ekle.",
                   "Tazelik şikâyeti belli bir tedarikçide toplanıyorsa teslimat gününü ya da tedarikçiyi değiştir."],
    },
    "zaman": {
        "genel": ["İşin ne kadar süreceğini baştan söyle; verilen süreyi aşacaksan müşteriye sen haber ver.",
                  "Gecikmelerin hangi gün ve saatte yığıldığını bir hafta not et; o saate bir kişi daha koy ya da iş kabulünü sınırla.",
                  "Bekleyen müşteriye 'sıradasınız, şu kadar kaldı' demek, beklemenin kendisinden daha çok fark yaratır."],
        "restoran": ["Yoğun saatlerde masaya ilk uğrama ve siparişin çıkma süresini bir hafta ölç; hedef koy.",
                     "İçecekleri ve hazır olanı yemekten önce çıkar; masa boş beklemesin.",
                     "Mutfak yetişmiyorsa yoğun saatte menüyü kısalt ya da hazırlığı öne al."],
        "berber": ["Randevu aralarına on dakika pay bırak; geciken bir işlem günün tamamını kaydırmasın.",
                   "Gecikeceksen müşteriye gelmeden önce mesaj at.",
                   "Randevusuz geleni kabul ederken gerçek bekleme süresini söyle."],
        "terzi": ["Teslim gününü fişe yaz ve bir gün pay bırakarak söz ver.",
                  "İş hazır olunca müşteriye mesaj at; boşuna gelip dönmesin.",
                  "Yetişmeyecek işi kabul ederken söyle; geç teslim, hiç almamaktan daha çok şikâyet getirir."],
        "oto": ["Aracı alırken teslim saatini yaz; parça bekleniyorsa aynı gün haber ver.",
                "Kısa işler için ayrı bir sıra aç; yağ değişimi büyük onarımın arkasında beklemesin.",
                "Bekleyen müşteri için tahmini süreyi görünür bir yere yaz."],
        "market": ["Kasada üç kişiden fazla sıra olunca ikinci kasayı aç; bunu kural yap.",
                   "Yoğun saatleri bir hafta not et; o saatlerde reyon dizmeyi bırakıp kasaya geç.",
                   "Az ürünü olan müşteri için hızlı kasa ya da öncelik uygula."],
    },
    "ilgi": {
        "genel": ["Her müşteriyi içeri girdiği ilk yarım dakikada selamla; meşgulsen 'hemen geliyorum' de.",
                  "Şikâyeti savunmaya geçmeden dinle, özür dile, ne yapacağını söyle.",
                  "Şikâyetler belli bir çalışanda toplanıyorsa onunla baş başa, örnek cümleleri göstererek konuş."],
    },
    "temizlik": {
        "genel": ["Açılışta ve gün ortasında yapılan kısa bir temizlik listesi as; yapan kişi saatini yazsın.",
                  "Müşterinin ilk gördüğü yerleri (giriş, masa, tezgâh, tuvalet) her saat başı kontrol et.",
                  "Şikâyet edilen yeri bugün düzelt ve bir hafta boyunca her gün kendin bak."],
    },
    "fiyat": {
        "genel": ["Fiyatları görünür yaz; hesapta sürpriz çıkması, fiyatın yüksek olmasından daha çok şikâyet getirir.",
                  "Pahalı bulunan ürünün yanına neyin dahil olduğunu yaz: porsiyon, malzeme, garanti.",
                  "En çok 'pahalı' denen kalemi bölgedeki iki rakiple karşılaştır; fark büyükse ya fiyatı ya sunumu değiştir."],
    },
    "ortam": {
        "genel": ["Şikâyet edilen şeyi (gürültü, sıcaklık, koku, yer darlığı) yoğun saatte müşteri gibi oturup kendin dene.",
                  "Otopark ya da ulaşım sorunu varsa en yakın park yerini ve tarifini profilinde ve kapıda yaz.",
                  "Müzik sesi ve masa arası gibi kolay değişenleri bir hafta dene, yorumlara etkisine bak."],
    },
}

# Urunun onundeki kelime olarak sayilmayacaklar ("çok pide" bir urun degildir)
ON_KELIME_DISI = set("""ve de da bir çok ile hem en bu şu o için ama gibi daha güzel lezzetli harika özellikle biz ben
yanında gelen olarak ayrıca hele tabi tabii tek her iki üç ilk son yine bile ise ya veya sonra önce benim bizim
kadar göre diye değil hiç bence aynı diğer bazı tüm bütün büyük küçük sıcak soğuk taze enfes nefis muhteşem
efsane mükemmel kötü berbat fena iyi şahane leziz denedik yedik söyledik aldık istedik içtik gerçekten kesinlikle""".split())
AYLAR = ["Oca", "Şub", "Mar", "Nis", "May", "Haz", "Tem", "Ağu", "Eyl", "Eki", "Kas", "Ara"]


def model_yukle():
    global _model
    if _model is None and not SAHTE:
        import torch
        from sentence_transformers import SentenceTransformer
        cihaz = "cuda" if torch.cuda.is_available() else "cpu"
        _model = SentenceTransformer(str(KLASOR / "Bilge-embedding-1B"), trust_remote_code=True,
                                     device=cihaz, model_kwargs={"dtype": torch.bfloat16})
    return _model


def sayiya_cevir(metinler, prompt_name):
    """Metinleri modelle sayi dizilerine cevirir (her metin 2048 sayi)."""
    if SAHTE:
        from sklearn.feature_extraction.text import TfidfVectorizer
        v = TfidfVectorizer().fit_transform(metinler).toarray()
        n = np.linalg.norm(v, axis=1, keepdims=True); n[n == 0] = 1
        return (v / n).astype("float32")
    return model_yukle().encode(metinler, prompt_name=prompt_name, batch_size=16,
                                convert_to_numpy=True, normalize_embeddings=True).astype("float32")


def kucult(s):
    """Turkce'ye uygun kucuk harf (I -> ı, İ -> i)."""
    return s.replace("İ", "i").replace("I", "ı").lower()


# ---------------------------------------------------------------- okuma

def _tarih(x):
    if x is None or (isinstance(x, float) and np.isnan(x)) or str(x).strip() == "":
        return None
    t = pd.to_datetime(str(x), errors="coerce", utc=True)
    return None if pd.isna(t) else t.tz_localize(None)


def _puan(x):
    kelime = {"ONE": 1, "TWO": 2, "THREE": 3, "FOUR": 4, "FIVE": 5}
    if isinstance(x, str) and x.upper() in kelime:
        return kelime[x.upper()]
    try:
        p = int(float(x)); return p if 1 <= p <= 5 else None
    except (TypeError, ValueError):
        return None


def _google_json(yol):
    """Google Takeout'un verdigi reviews.json: yorum metni, tarihi ve puani.
    Yorum yapanin adi okunmaz; isletmenin verdigi cevaplar atlanir."""
    veri = json.loads(Path(yol).read_text(encoding="utf-8-sig", errors="ignore"))
    bulunan = []

    def gez(d):
        if isinstance(d, dict):
            c = d.get("comment")
            if isinstance(c, str) and c.strip():
                if "(Original)" in c:                 # Google'in ekledigi ceviriyi at, asil metni al
                    c = c.split("(Original)", 1)[1]
                bulunan.append({"metin": c, "tarih": _tarih(d.get("createTime") or d.get("updateTime")),
                                "puan": _puan(d.get("starRating"))})
            for k, v in d.items():
                if k != "reviewReply":                # isletme cevabi yorum degildir
                    gez(v)
        elif isinstance(d, list):
            for v in d:
                gez(v)

    gez(veri)
    return bulunan


_G_META = re.compile(r"^(local guide\s*·\s*|yerel rehber\s*·\s*)?\d+[.,]?\d*\s*(reviews?|yorum)(\s*·\s*\d+[.,]?\d*\s*(photos?|fotoğraf))?$", re.I)
_G_DUR = re.compile(r"^(see (translation|original)|çeviriyi göster|orijinali göster|photo \d+ in review|.*\((owner|sahibi|işletme sahibi)\)$|\W{0,6}\d+$)", re.I)
_G_ATLA = re.compile(r"^(new|yeni|[₺$€].*)$", re.I)
_G_BIRIM = (("day", 1), ("gün", 1), ("week", 7), ("hafta", 7), ("month", 30.4), ("ay", 30.4), ("year", 365), ("yıl", 365))


def _goreli_tarih(s):
    """'2 months ago', 'a year ago', '3 hafta önce' -> yaklasik tarih"""
    s = re.sub(r"^(edited|düzenlendi)\s*", "", s.strip(" ·").lower())
    m = re.match(r"^(\d+|an?|bir)\s+(\w+)\s+(ago|önce)$", s)
    if not m:
        return None
    n = int(m.group(1)) if m.group(1).isdigit() else 1
    gun = next((g for ad, g in _G_BIRIM if m.group(2).startswith(ad)), None)
    return None if gun is None else (pd.Timestamp.now().normalize() - pd.Timedelta(days=round(n * gun)))


def google_yapistirma(metin):
    """Google Haritalar'in yorumlar sayfasindan fareyle secilip kopyalanan ham metni ayiklar.
    Yorum yapanin adi, fotograf/begeni satirlari ve isletmenin cevaplari atilir.
    Doner: [{metin, tarih, puan, yarim}] ya da bu bicimde degilse None"""
    sat = [x.strip() for x in metin.splitlines() if x.strip()]
    # iki bicim var: "ad / 3 reviews / 2 months ago / yorum" ve "ad / Review from / Google / 4/5 / · 2 months ago / yorum"
    yildizli = [i for i, x in enumerate(sat) if re.fullmatch(r"[1-5]/5", x)]
    if len(yildizli) >= 2:
        def ad_satiri(i):
            j = i
            while j > 0 and sat[j - 1].lower() in ("review from", "google", "yorum kaynağı"):
                j -= 1
            return j - 1
        meta = [(i, ad_satiri(i), int(sat[i][0])) for i in yildizli]
    else:
        meta = [(i, i - 1, None) for i, x in enumerate(sat) if _G_META.match(x)]
    if len(meta) < 2:
        return None
    kayitlar = []
    bas = " ".join(x for x in sat[:max(meta[0][1], 0)] if not _G_DUR.match(x)).strip()
    if yildizli and len(bas) >= 15:                    # secim bir yorumun ortasindan baslamis: bastaki metin de bir yorum
        kayitlar.append({"metin": bas, "tarih": None, "puan": None, "yarim": False})
    for k, (i, _, yildiz) in enumerate(meta):
        son = meta[k + 1][1] if k + 1 < len(meta) else len(sat)      # sonraki yorumcunun ad satiri
        govde = []
        for x in sat[i + 2:son]:
            if _G_DUR.match(x):
                break
            if not govde and _G_ATLA.match(x):
                continue
            govde.append(x)
        t = " ".join(govde)
        yarim = bool(re.search(r"…\s*(more|daha fazla|devamı)$", t, re.I))
        t = re.sub(r"\s*…\s*(more|daha fazla|devamı)$", "", t, flags=re.I).strip()
        if t:
            kayitlar.append({"metin": t, "tarih": _goreli_tarih(sat[i + 1]) if i + 1 < len(sat) else None, "puan": yildiz, "yarim": yarim})
    return kayitlar or None


def yorumlari_oku(metin, dosya):
    """Yuklenen dosyadan ve/veya yapistirilan metinden yorumlari okur: [{metin, tarih, puan}]"""
    kayitlar = []
    if dosya:
        yol = Path(dosya)
        uz = yol.suffix.lower()
        if uz == ".json":
            kayitlar += _google_json(yol)
        elif uz == ".csv":
            df = pd.read_csv(yol, encoding="utf-8-sig")
            ad = {kucult(str(c)).strip(): c for c in df.columns}
            sec = lambda *ad_lar: next((ad[a] for a in ad_lar if a in ad), None)
            ys = sec("yorum", "comment", "text", "review", "metin") or df.columns[0]
            ts = sec("tarih", "date", "createtime", "create_time", "zaman")
            ps = sec("puan", "rating", "starrating", "yıldız", "yildiz")
            for _, r in df.iterrows():
                kayitlar.append({"metin": str(r[ys]), "tarih": _tarih(r[ts]) if ts else None,
                                 "puan": _puan(r[ps]) if ps else None})
        else:
            ham_m = yol.read_text(encoding="utf-8-sig", errors="ignore")
            kayitlar += google_yapistirma(ham_m) or [{"metin": s, "tarih": None, "puan": None} for s in ham_m.splitlines()]
    if metin:
        kayitlar += google_yapistirma(metin) or [{"metin": s, "tarih": None, "puan": None} for s in metin.splitlines()]
    temiz, gorulen = [], set()
    for k in kayitlar:
        s = re.sub(r"\s+", " ", k["metin"]).strip(" -•*\t")
        if len(s) < 8 or kucult(s) in gorulen or s.lower() == "nan":
            continue
        gorulen.add(kucult(s)); temiz.append({**k, "metin": s})
    return temiz


def cumlelere_bol(yorumlar):
    """Uzun yorum birden cok konudan bahseder; her cumle ayri ele alinir.
    Doner: (cumleler, her cumlenin hangi yoruma ait oldugu)"""
    parcalar, sahip, gorulen = [], [], set()
    for i, y in enumerate(yorumlar):
        once = len(parcalar)
        ham_p, birlesik = re.split(r"(?<=[.!?…])\s+|\s*;\s*|\n+", y["metin"]), []
        for c in ham_p:      # "3. gittiğimde" gibi sira sayisindan sonra bolme: parcayi oncekine geri ekle
            if birlesik and re.search(r"\d\.$", birlesik[-1]) and re.match(r"[a-zçğıöşü]", c):
                birlesik[-1] += " " + c
            else:
                birlesik.append(c)
        for c in birlesik:
            c = c.strip(" .,:;-")
            if len(c) < 15 or kucult(c) in gorulen:
                continue
            gorulen.add(kucult(c)); parcalar.append(c); sahip.append(i)
        if len(parcalar) == once:                 # cok kisa yorum ("Çok güzeldi."): bolmeden oldugu gibi al
            c = y["metin"].strip(" .,:;-")
            if kucult(c) not in gorulen:
                gorulen.add(kucult(c)); parcalar.append(c); sahip.append(i)
    return parcalar, sahip


def konulari_oku(metin):
    konular = []
    for s in (metin or "").splitlines():
        s = s.strip()
        if s:
            ad, _, aciklama = s.partition(":")
            konular.append((ad.strip(), aciklama.strip() or ad.strip()))
    return konular


# ---------------------------------------------------------------- urunler

def urunleri_bul(cumleler, liste=None):
    """Cumlelerde gecen urunleri bulur. "Burdur şiş" gibi sik gecen ikilileri ayri urun sayar.
    Doner: {urun adi: [cumle numaralari]}"""
    liste = URUNLER if liste is None else liste
    kelimeler = [re.findall(r"[^\W\d_]+", kucult(c)) for c in cumleler]
    genel, ikili, yuzey = {}, {}, {}
    for i, ks in enumerate(kelimeler):
        for j, k in enumerate(ks):
            for ad, kokler in liste:
                if any(k.startswith(kok) and len(k) - len(kok) <= 6 for kok in kokler):
                    genel.setdefault(ad, set()).add(i)
                    if j > 0 and len(ks[j - 1]) >= 3 and ks[j - 1] not in ON_KELIME_DISI \
                            and not any(ks[j - 1].startswith(kk) for _, kl in liste for kk in kl):
                        ikili.setdefault((ks[j - 1], ad), set()).add(i)
                        yuzey.setdefault((ks[j - 1], ad), []).append(k)
                    break
    sonuc = {}
    for (on, ad), idx in ikili.items():
        if len(idx) >= 3 and len(idx) >= 0.2 * len(genel[ad]):     # yeterince sik gecen ozel urun
            bicimler, kok = yuzey[(on, ad)], kucult(ad)
            ekli = [b_ for b_ in bicimler if b_.startswith(kok + "s") and len(b_) >= len(kok) + 2]
            son = ekli[0][:len(kok) + 2] if len(ekli) >= 0.8 * len(bicimler) else kok   # "kabak tatlısı" gibi tamlamalar
            sonuc[f"{on.capitalize()} {son}"] = idx
            genel[ad] = genel[ad] - idx
    for ad, idx in genel.items():
        if len(idx) >= 2:
            sonuc[ad] = idx
    return {ad: sorted(idx) for ad, idx in sonuc.items()}


# ---------------------------------------------------------------- analiz

def _ay_adi(p):
    return f"{AYLAR[p.month - 1]} {p.year}"


def analiz_veri(metin, dosya, konu_metni=None, tur="restoran"):
    """Butun analizi yapar; arayuzun gosterecegi veriyi sozluk olarak dondurur."""
    basla = time.time()
    ham = yorumlari_oku(metin, dosya)
    yorumlar, sahip = cumlelere_bol(ham)
    sahip = np.array(sahip, dtype=int)
    n = len(yorumlar)
    if n < 1:
        return {"hata": "Okunacak bir yorum bulunamadı. Yorumu kutuya yazıp ya da dosyayı kontrol edip tekrar dene."}
    if n > 3000:
        return {"hata": "Tek seferde en fazla 3000 cümle incelenebiliyor. Dosyayı bölüp tekrar dene."}
    isletme = ISLETME_TURLERI.get(tur) or ISLETME_TURLERI["restoran"]
    konular = konulari_oku(konu_metni) or konulari_oku(isletme["konular"])
    if len(konular) < 2:
        return {"hata": "En az iki konu yazman gerekiyor."}

    # Tek seferde: cumleler + ovgu/sikayet ornek cumleleri + konu tarifleri
    ek = [OLUMLU, OLUMSUZ] + [f"{a}: {t}" for a, t in konular]
    dv = sayiya_cevir(yorumlar + ek, "classification")
    cv, konu_v = dv[:n], dv[n + 2:]
    fark = cv @ dv[n] - cv @ dv[n + 1] - DUYGU_KAYDIRMA
    duygu = np.where(fark > NOTR_ESIGI, "olumlu", np.where(fark < -NOTR_ESIGI, "olumsuz", "nötr"))
    # Yildiz varsa kararsiz cumlelerde hakem olur: 1-2 yildizli yorumun notr cumlesi sikayet sayilir,
    # 5 yildizli yorumun zayif "sikayeti" notre cekilir. Belirgin cumlelere dokunulmaz.
    yildiz = np.array([ham[h]["puan"] or 0 for h in sahip.tolist()])
    duygu = np.where((yildiz >= 1) & (yildiz <= 2) & (duygu == "nötr"), "olumsuz", duygu)
    duygu = np.where((yildiz == 5) & (duygu == "olumsuz") & (fark > -0.06), "nötr", duygu)

    # Her cumle anlamca en yakin konuya gider; ikinci konu cok yakinsa ona da girer
    yakinlik = cv @ konu_v.T
    adlar = [k[0] for k in konular]
    genel = {i for i, ad in enumerate(adlar) if kucult(ad).startswith("genel")}
    sira = np.argsort(-yakinlik, axis=1)
    secim = []
    for i in range(n):
        b1, b2 = int(sira[i, 0]), int(sira[i, 1])
        ikisi = b1 not in genel and b2 not in genel and yakinlik[i, b1] - yakinlik[i, b2] <= COK_KONU_PAYI
        g0 = min(genel) if genel else None
        if genel and not SAHTE and b1 != g0 and yakinlik[i, b1] < ZAYIF_KONU and yakinlik[i, b1] - yakinlik[i, g0] < GENEL_PAYI:
            secim.append([min(genel)])            # belirli bir konusu yok: yanlis konuya yazma
        else:
            secim.append([b1, b2] if ikisi else [b1])

    def satir(ad, idx, guc):
        """Bir konu ya da urun icin: kac yorumda geciyor, kacinda ovgu, kacinda sikayet var.
        Sayilar yorum (musteri) sayisidir; ornekler o konudaki en belirgin cumlelerdir."""
        idx = np.asarray(idx, dtype=int)
        neg, poz = idx[duygu[idx] == "olumsuz"], idx[duygu[idx] == "olumlu"]
        en = lambda x: [yorumlar[i] for i in x[np.argsort(-guc[x])[:3]]]
        return {"konu": ad, "n": int(len(set(sahip[idx]))), "poz": int(len(set(sahip[poz]))),
                "neg": int(len(set(sahip[neg]))), "poz_ornek": en(poz), "neg_ornek": en(neg)}

    uye = {g: [i for i in range(n) if g in secim[i]] for g in range(len(adlar))}
    satirlar = [satir(adlar[g], uye[g], yakinlik[:, g]) for g in uye if uye[g]]
    satirlar.sort(key=lambda r: -r["n"])

    # Urun urun: cumlenin ovgu/sikayet olusu o cumlede gecen urune yazilir
    belirginlik = np.abs(fark)
    urunler = [satir(ad, idx, belirginlik) for ad, idx in urunleri_bul(yorumlar, isletme["urunler"]).items()]
    urunler.sort(key=lambda r: -r["n"])

    veri = {"tur": tur if tur in ISLETME_TURLERI else "restoran", "tur_ad": isletme["ad"], "kalem": isletme["kalem"],
            "yorum": len(ham), "cumle": n,
            "ovgulu": int(len(set(sahip[duygu == "olumlu"]))),      # icinde en az bir ovgu cumlesi olan yorum
            "sikayetli": int(len(set(sahip[duygu == "olumsuz"]))),   # icinde en az bir sikayet cumlesi olan yorum
            "sure": 0.0,
            "satirlar": satirlar, "urunler": urunler[:25],
            "zaman": _zaman(ham, sahip, duygu, uye, adlar),
            "cumleler": [{"yorum": int(h) + 1, "cumle": y, "konu": " + ".join(adlar[g] for g in s_), "duygu": d}
                         for h, y, s_, d in zip(sahip.tolist(), yorumlar, secim, duygu.tolist())]}

    yarim = sum(1 for k in ham if k.get("yarim"))
    if yarim:
        veri["uyari"] = f"{yarim} yorum yarım kopyalanmış (sonu “… More” ile bitiyor); o yorumların yalnızca görünen kısmı incelendi."
    veri["karne"] = _karne(veri["tur"], adlar, uye, sahip, duygu, yorumlar, belirginlik, veri["zaman"])

    if not ACIK:      # esik ayari yapabilmek icin, yalnizca yerel kullanimda
        try:
            ay = pd.DataFrame({"yorum_no": sahip + 1, "yildiz": [ham[h]["puan"] for h in sahip.tolist()],
                               "cumle": yorumlar, "duygu": duygu, "duygu_farki": fark.round(4),
                               "konular": [" + ".join(adlar[g] for g in s_) for s_ in secim]})
            for g, ad in enumerate(adlar):
                ay[ad] = yakinlik[:, g].round(4)
            ay.to_csv(KLASOR / "son_analiz_ayrinti.csv", index=False, encoding="utf-8-sig")
        except OSError:
            pass
    veri["sure"] = round(time.time() - basla, 2)
    if not ACIK:      # hiz ve genel sayilar; yalnizca yerel kullanimda
        try:
            (KLASOR / "son_analiz_ozet.json").write_text(json.dumps(
                {k: veri[k] for k in ("tur", "yorum", "cumle", "ovgulu", "sikayetli", "sure")} |
                {"karne": {"puan": veri["karne"]["puan"], "alanlar": [{k: a_.get(k) for k in ("ad", "puan", "poz", "neg", "egilim")} for a_ in veri["karne"]["alanlar"]]},
                 "konular": [{k: r[k] for k in ("konu", "n", "poz", "neg")} for r in satirlar],
                 "urunler": [{k: r[k] for k in ("konu", "n", "poz", "neg")} for r in urunler[:25]],
                 "zaman": {k: v for k, v in veri["zaman"].items() if k != "aylar"},
                 "kaynak": {"dosya": Path(dosya).suffix.lower() if dosya else None, "kutuya_yazilan": bool(metin and metin.strip()),
                            "tarihli_yorum": sum(k["tarih"] is not None for k in ham)}}, ensure_ascii=False, indent=1), encoding="utf-8")
        except OSError:
            pass
    return veri


def _seviye(puan):
    return "Güçlü" if puan >= 80 else "İyi" if puan >= 65 else "Dikkat" if puan >= 45 else "Zayıf"


def _karne(tur, adlar, uye, sahip, duygu, yorumlar, guc, zaman):
    """Performans karnesi: alti alanda 0-100 puan. Puan yalnizca yorumlara dayanir:
    o alanda ovgu iceren yorumlarin, ovgu + sikayet iceren yorumlara orani (az veride ortaya cekilir)."""
    alanlar, toplam_agirlik, toplam = [], 0, 0.0
    for kod, ad in ALANLAR:
        gs = [g for g in uye if uye[g] and alan_bul(adlar[g]) == kod and not kucult(adlar[g]).startswith("genel")]
        idx = np.array(sorted({i for g in gs for i in uye[g]}), dtype=int)
        if not len(idx):
            alanlar.append({"kod": kod, "ad": ad, "puan": None, "konular": []}); continue
        neg, poz = idx[duygu[idx] == "olumsuz"], idx[duygu[idx] == "olumlu"]
        p, n_ = len(set(sahip[poz])), len(set(sahip[neg]))
        en = lambda x: [yorumlar[i] for i in x[np.argsort(-guc[x])[:3]]]
        kayit = {"kod": kod, "ad": ad, "konular": [adlar[g] for g in gs], "n": int(len(set(sahip[idx]))),
                 "poz": int(p), "neg": int(n_), "poz_ornek": en(poz), "neg_ornek": en(neg),
                 "puan": None, "seviye": None, "veri_az": p + n_ < 5, "egilim": None,
                 "oneriler": ONERILER[kod].get(tur) or ONERILER[kod]["genel"]}
        if not n_:      # sikayet yoksa "sikayet edilen seyi duzelt" demek anlamsiz: yalnizca koruyucu adimlar
            kayit["oneriler"] = [o for o in kayit["oneriler"] if "ikâyet" not in o and "pahalı" not in o.lower()][:2] \
                                or ["Bu alanda şikâyet yok; şu an yaptığını değiştirme."]
        if p + n_:
            kayit["puan"] = int(round(100 * (p + 1) / (p + n_ + 2)))
            kayit["seviye"] = _seviye(kayit["puan"])
            toplam += kayit["puan"] * (p + n_); toplam_agirlik += p + n_
        if zaman.get("var"):          # son donemde bu alanda sikayet payi artti mi
            zs = [r for r in zaman["satirlar"] if r["konu"] in kayit["konular"]]
            on, onn = sum(r["once_n"] for r in zs), sum(r["once_neg"] for r in zs)
            sn, snn = sum(r["son_n"] for r in zs), sum(r["son_neg"] for r in zs)
            if on >= 3 and sn >= 3:
                fark = round(100 * snn / sn) - round(100 * onn / on)
                kayit["egilim"] = "kotu" if fark > 5 else "iyi" if fark < -5 else "ayni"
        alanlar.append(kayit)
    genel = int(round(toplam / toplam_agirlik)) if toplam_agirlik else None
    return {"puan": genel, "seviye": _seviye(genel) if genel is not None else None,
            "dayanak": int(toplam_agirlik), "alanlar": alanlar}


def _zaman(ham, sahip, duygu, uye, adlar):
    """Yorumlarin tarihi varsa: ay ay dokum ve 'onceki donem / son donem' karsilastirmasi.
    Butun sayilar yorum sayisidir."""
    Y = len(ham)
    ay = [pd.Period(k["tarih"], "M") if k["tarih"] is not None else None for k in ham]
    kullanilan = sorted(set(sahip.tolist()))
    if np.mean([ay[y] is not None for y in kullanilan]) < 0.6:
        return {"var": False}
    dolu = sorted({ay[y] for y in kullanilan if ay[y] is not None})
    if len(dolu) < 2:
        return {"var": False}
    neg_y = np.zeros(Y, dtype=bool); neg_y[sahip[duygu == "olumsuz"]] = True
    poz_y = np.zeros(Y, dtype=bool); poz_y[sahip[duygu == "olumlu"]] = True
    var_y = np.zeros(Y, dtype=bool); var_y[kullanilan] = True
    var_y &= np.array([a is not None and a >= dolu[-1] - 23 for a in ay])     # yalnizca son iki yil: eski yorumlarla "degisim" denmez
    aylar = []
    for p in pd.period_range(dolu[0], dolu[-1], freq="M")[-18:]:
        m = np.array([a == p for a in ay]) & var_y
        aylar.append({"ay": _ay_adi(p), "n": int(m.sum()), "poz": int((m & poz_y).sum()), "neg": int((m & neg_y).sum())})

    def bol(esik):
        return (np.array([a is not None and a >= esik for a in ay]) & var_y,
                np.array([a is not None and a < esik for a in ay]) & var_y)
    esik = dolu[-1] - 2                      # son donem: son 3 ay
    son, once = bol(esik)
    if once.sum() < 5 or son.sum() < 5:      # veri azsa ortadan ikiye bol
        sirali = sorted(ay[y] for y in np.flatnonzero(var_y))
        if not sirali:
            return {"var": False, "neden": "az"}
        esik = sirali[len(sirali) // 2]
        son, once = bol(esik)
    if once.sum() < 5 or son.sum() < 5:
        return {"var": False, "neden": "az"}
    satirlar = []
    for g, idx in uye.items():
        if not idx:
            continue
        idx = np.asarray(idx, dtype=int)
        gec = np.zeros(Y, dtype=bool); gec[sahip[idx]] = True                       # konudan bahseden yorumlar
        sik = np.zeros(Y, dtype=bool); sik[sahip[idx[duygu[idx] == "olumsuz"]]] = True   # o konuda sikayet eden yorumlar
        satirlar.append({"konu": adlar[g], "once_n": int((gec & once).sum()), "once_neg": int((sik & once).sum()),
                         "son_n": int((gec & son).sum()), "son_neg": int((sik & son).sum())})
    satirlar.sort(key=lambda r: -(r["once_neg"] + r["son_neg"]))
    once_aylar = [a for a in dolu if dolu[-1] - 23 <= a < esik]
    return {"var": True, "aylar": aylar,
            "once_ad": f"{_ay_adi(once_aylar[0])} – {_ay_adi(once_aylar[-1])}" if len(once_aylar) > 1 else _ay_adi(once_aylar[0]),
            "son_ad": f"{_ay_adi(esik)} – {_ay_adi(dolu[-1])}" if esik != dolu[-1] else _ay_adi(esik),
            "once": {"n": int(once.sum()), "neg": int((once & neg_y).sum())},
            "son": {"n": int(son.sum()), "neg": int((son & neg_y).sum())},
            "satirlar": satirlar}
